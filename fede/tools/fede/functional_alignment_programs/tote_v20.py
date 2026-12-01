"""TIAGO fork-lift tool qualification v20; bounded measured endpoint settling."""

def native_subset_mask(parent, pixels_uv, point_indices):
  height, width = parent['shape']
  pixels = np.asarray(pixels_uv)
  if pixels.ndim != 2 or pixels.shape[1] != 2:
    raise ValueError('native point/pixel mapping has invalid shape')
  selected = np.zeros(height * width, dtype=bool)
  for start, count in parent['runs']:
    selected[start:start + count] = True
  wanted = pixels[np.asarray(point_indices, dtype=int)]
  if not bool(np.all(np.isfinite(wanted))) or bool(np.any(wanted != wanted.astype(int))) or bool(np.any(wanted[:, 0] < 0)) or bool(np.any(wanted[:, 0] >= width)) or bool(np.any(wanted[:, 1] < 0)) or bool(np.any(wanted[:, 1] >= height)):
    raise ValueError('ROI pixel is outside its actual native parent mask')
  actual = (wanted[:, 1] * width + wanted[:, 0]).astype(int)
  if bool(np.any(~selected[actual])):
    raise ValueError('ROI pixel is outside its actual native parent mask')
  actual = actual[np.argsort(actual)]
  if bool(np.any(actual[1:] == actual[:-1])):
    raise ValueError('native point/pixel subset is not one-to-one')
  runs = []
  if len(actual):
    starts = np.concatenate((np.asarray([0]), np.nonzero(actual[1:] != actual[:-1] + 1)[0] + 1))
    ends = np.concatenate((starts[1:] - 1, np.asarray([len(actual) - 1])))
    for start, end in zip(starts, ends):
      runs.append([int(actual[start]), int(actual[end] - actual[start] + 1)])
  result = dict(parent)
  result['runs'] = runs
  result['subset_scope'] = 'actual native semantic pixels with valid depth inside authored handle rail'
  return result

def authored_handle_roi(item, site):
  if item.get('collision_model') != 'compound_open_top_with_end_grip_apertures':
    return None
  half = np.asarray(item['half_extents_xyz'])
  position = np.asarray(site['position_local_xyz'])
  direction = np.asarray(site['approach_xyz'])
  sign = -1.0 if position[0] < 0.0 else 1.0
  if not np.allclose(position, [sign * half[0], 0.0, half[2] - 0.07], atol=1e-06) or not np.allclose(direction, [-sign, 0.0, 0.0], atol=1e-06):
    return None
  centre = np.asarray([sign * (half[0] - 0.009), 0.0, half[2] - 0.018])
  radius = np.asarray([0.009, 0.07, 0.0125])
  return {'lower_local': (centre - radius).tolist(), 'upper_local': (centre + radius).tolist(), 'source_contact_primitive': 'end_top_' + str(int(sign)), 'region_scope': 'source upper-rail segment spanning authored .14m handle aperture; partial cargo geometry', 'wall_thickness_m': 0.018, 'rail_height_m': 0.025, 'authored_aperture_width_m': 0.14, 'authoring_reference': 'tools/build_tote_exchange_scenes.py:Builder.tote end_top contact pieces', 'authoring_reference_sha256': 'sha256:0bf474e219dba83d4ee9c7ce8aa29b89793c60ad89943fc67f0d782f72858688', 'grasp_verified': False, 'full_cargo_grasp_claimed': False}

def capture_tote_native_proposals(api, memory, stage):
  if memory.get('grasp_proposal') is not None:
    return
  history = memory.setdefault('grasp_proposal_captures', [])
  if len(history) >= 3:
    return
  clock = api.get_robot_state()['timestamp_s']
  segmented = api.segment_text('head', 'box')
  manifest = api.knowledge('native_manifest')
  bins = {item['id']: item for item in manifest['bins']}
  observation = api.observe()
  actual_bins = observation['world_fact']['tote_exchange']['bins']
  record = {'stage': stage, 'timestamp_s': clock, 'segmentation': segmented, 'attempts': [], 'parent_clouds': [], 'native_actions_added': 0, 'actual_motor_controller_changed': False, 'grasp_verified': False, 'proposal_consumed_by_bilateral_controller': False}
  history.append(record)
  indexed = list(zip(segmented.get('labels', []), segmented.get('masks', [])))
  indexed.sort(key=lambda pair: pair[0] in bins)
  for identity, parent in indexed[:12]:
    cloud = api.mask_to_point_cloud(parent, 'head', 'world')
    if cloud.get('pixel_shape') != parent['shape'] or cloud.get('timestamp_s') != parent['timestamp_s'] or len(cloud.get('pixels_uv', [])) != len(cloud['points']) or (not str(cloud.get('source_mask_sha256', '')).startswith('sha256:')):
      raise ValueError('native valid-depth point/pixel/mask provenance is missing')
    parent_generated = api.generate_grasps('head', parent, arm='left', max_candidates=32)
    if parent_generated.get('cloud_sha256') is not None and (parent_generated.get('cloud_timestamp_s') != cloud['timestamp_s'] or parent_generated.get('cloud_point_count') != len(cloud['points']) or parent_generated.get('source_mask_sha256') != cloud['source_mask_sha256']):
      raise ValueError('actual parent cloud changed during read-only proposal capture')
    parent_index = len(record['parent_clouds'])
    record['parent_clouds'].append({'object_id': identity, 'parent_mask': parent, 'parent_mask_sha256': cloud['source_mask_sha256'], 'point_cloud': cloud, 'points_sha256': parent_generated.get('cloud_sha256'), 'parent_generated_geometry': parent_generated, 'uncropped_native_points_retained': True, 'physical_grasp_verified': False})
    base = {'object_id': identity, 'parent_mask': parent, 'parent_mask_sha256': cloud['source_mask_sha256'], 'parent_cloud_points': len(cloud['points']), 'timestamp_s': cloud['timestamp_s'], 'pixel_camera': cloud['pixel_camera'], 'pixel_shape': cloud['pixel_shape'], 'parent_cloud_record_index': parent_index, 'parent_cloud_sha256': parent_generated.get('cloud_sha256')}
    if len(cloud['points']) < 12:
      record['attempts'].append(dict(base, reason='insufficient actual positive-depth parent pixels'))
      continue
    masks = []
    if identity not in bins:
      masks.append((parent, {'scope': 'whole actual visible non-bin entity', 'full_cargo_grasp_claimed': False}))
    else:
      item = bins[identity]
      actual = actual_bins.get(identity)
      if actual is None:
        record['attempts'].append(dict(base, reason='native tote pose unavailable'))
        continue
      world = pose_frame(actual['position'], [actual['quaternion_xyzw'][3], *actual['quaternion_xyzw'][:3]])
      inverse = np.linalg.inv(world)
      points = np.asarray(cloud['points'])
      local = points @ inverse[:3, :3].T + inverse[:3, 3]
      for site_index, site in enumerate(item.get('grasp_sites', [])):
        roi = authored_handle_roi(item, site)
        if roi is None:
          record['attempts'].append(dict(base, reason='no explicit supported source handle contact region', site_index=site_index))
          continue
        low, high = (np.asarray(roi['lower_local']), np.asarray(roi['upper_local']))
        indices = np.nonzero(np.all((local >= low) & (local <= high), axis=1))[0]
        site_world = world @ np.asarray([*site['position_local_xyz'], 1.0])
        details = dict(roi, site_index=site_index, source_grasp_site=site, measured_tote_world_pose=world.tolist(), grasp_site_world_position=site_world[:3].tolist(), selected_parent_point_indices=indices.tolist(), selected_native_pixels_uv=np.asarray(cloud['pixels_uv'])[indices].tolist(), selected_point_count=len(indices))
        if len(indices) < 12:
          record['attempts'].append(dict(base, roi=details, reason='no sufficient actual visible handle-region pixels'))
          continue
        masks.append((native_subset_mask(parent, cloud['pixels_uv'], indices), details))
    for subset, details in masks:
      generated = parent_generated if identity not in bins else api.generate_grasps('head', subset, arm='left', max_candidates=32)
      proposal = api.select_grasp(generated, strategy='highest_score')
      attempt = dict(base, roi=details, actual_subset_mask=subset, generated=generated, selection=proposal, reason=generated.get('reason'))
      record['attempts'].append(attempt)
      if proposal is not None:
        if proposal.get('pose_contract') != 'native_tcp' or proposal.get('grasp_verified') is not False:
          raise ValueError('native proposal has incompatible TCP or physical verification claim')
        memory['grasp_proposal'] = proposal
        memory['grasp_proposal_status'] = 'selected_native_tcp_geometry_only'
        memory['grasp_proposal_capture_stage'] = stage
        break
    if memory.get('grasp_proposal') is not None:
      break
  record['native_time_after'] = api.get_robot_state()['timestamp_s']
  if record['native_time_after'] != clock:
    raise ValueError('read-only proposal capture unexpectedly advanced native time')
  if memory.get('grasp_proposal') is None:
    memory['grasp_proposal_status'] = 'no_fit_or_visible_authored_handle_region; positive selection remains unverified'

def plan_summary(value):
  if not value.get('ok'):
    context = value.get('diagnostics', {}).get('planning_context', {})
    return {'ok': False, 'error': value.get('error'), 'status': value.get('status'), 'scene_hash': context.get('scene_hash'), 'collision_aware': value.get('collision_aware')}
  path = value['trajectory']
  return {'ok': True, 'collision_aware': value.get('collision_aware'), 'trajectory': {key: path.get(key) for key in ['joint_positions', 'expected_start', 'joint_names', 'arm', 'dt_s', 'planner', 'planning_provider', 'planning_diagnostics']}, 'scene_hash': path['planning_context']['scene_hash'], 'attachments': [{'object_id': row['object_id'], 'carrier': row['carrier'], 'arms': row['arms'], 'sphere_count': len(row['spheres']), 'contained_by': row.get('contained_by')} for row in path['planning_context']['attachments']]}

def policy_tools(api, memory, public_task):
  before = api.observe()
  state = api.get_robot_state()
  memory['initial_state'] = state
  memory['task_context'] = api.get_task_context()
  memory['skill_read'] = api.read_skill('aspire.working.navigation', start=35, end=52)
  read = memory['skill_read']
  memory['skill_usage'] = api.report_skill_usage(read['skill_id'], read['version'], read['skill_hash'], 'useful', ['inspected frozen navigation guidance before measured route planning'])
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
    cropped = api.crop_point_cloud(cloud, [-100.0, -100.0, -100.0], [100.0, 100.0, 100.0])
    memory['cropped_geometry'] = api.estimate_geometry(cropped)
  capture_tote_native_proposals(api, memory, 'initial_tools')
  target = list(state['arms']['left']['joint_positions'])
  target[0] += 0.02
  plan = api.plan_motion(target, arm='left', strategy={'trajectory_planner': 'curobo'})
  memory['single_plan'] = plan_summary(plan)
  if plan['ok']:
    memory['single_execution'] = api.execute_trajectory(plan['trajectory'])
    if memory['single_execution']['ok']:
      measured = memory['single_execution']['robot_state']['arms']['left']['joint_positions']
      expected = plan['trajectory']['joint_positions'][-1]
      memory['single_readback_error_rad'] = max((abs(a - b) for a, b in zip(measured, expected)))
      memory['single_measured_displacement_rad'] = max((abs(a - b) for a, b in zip(measured, memory['initial_state']['arms']['left']['joint_positions'])))
  updated = api.get_robot_state()
  memory['known_nonzero_pose'] = updated['arms']['left']['end_effector_pose']
  targets = {}
  for arm in ['left', 'right']:
    values = list(updated['arms'][arm]['joint_positions'])
    values[0] += 0.02
    targets[arm] = values
  plan = api.plan_synchronized_motion(targets, strategy={'trajectory_planner': 'curobo'})
  memory['dual_plan'] = plan_summary(plan)
  if plan['ok']:
    memory['dual_execution'] = api.execute_trajectory(plan['trajectory'])
    if memory['dual_execution']['ok']:
      memory['dual_readback_errors_rad'] = {arm: max((abs(a - b) for a, b in zip(memory['dual_execution']['robot_state']['arms'][arm]['joint_positions'], values[-1]))) for arm, values in plan['trajectory']['joint_positions'].items()}
  updated = api.get_robot_state()
  desired = memory['initial_state']['arms']['left']['end_effector_pose']
  memory['source_ik_nonzero'] = api.solve_ik(desired, arm='left')
  plan = api.plan_motion(desired, arm='left', strategy={'trajectory_planner': 'curobo'})
  memory['pose_plan'] = plan_summary(plan)
  if plan['ok']:
    memory['pose_execution'] = api.execute_trajectory(plan['trajectory'])
    if memory['pose_execution']['ok']:
      actual = memory['pose_execution']['robot_state']['arms']['left']['end_effector_pose']
      memory['pose_readback_position_error_m'] = float(np.linalg.norm(np.asarray(actual['position']) - desired['position']))
      dot = abs(sum((a * b for a, b in zip(actual['quaternion_wxyz'], desired['quaternion_wxyz']))))
      memory['pose_readback_rotation_error_rad'] = 2 * math.acos(min(1.0, dot))
  state = api.get_robot_state()
  memory['move_joints'] = api.move_to_joints(memory['initial_state']['arms']['left']['joint_positions'], arm='left')
  state = api.get_robot_state()
  desired = memory['known_nonzero_pose']
  memory['move_pose'] = api.move_to_pose(desired, arm='left', tolerance=0.02, strategy={'trajectory_planner': 'curobo'})
  state = api.get_robot_state()
  memory['move_dual'] = api.move_synchronized({arm: memory['initial_state']['arms'][arm]['joint_positions'] for arm in ['left', 'right']}, tolerance=0.02, strategy={'trajectory_planner': 'curobo'})
  memory['home'] = api.go_home(arm='left')
  state = api.get_robot_state()
  memory['step'] = api.step({'arms': {'left': {'mode': 'joint_position', 'target': state['arms']['left']['joint_positions']}}})
  state = api.get_robot_state()
  goal = list(state['arms']['left']['joint_positions'])
  goal[0] += 0.01
  stale = api.plan_motion(goal, arm='left', strategy={'trajectory_planner': 'curobo'})
  other = list(state['arms']['right']['joint_positions'])
  other[0] += 0.04
  memory['change_other_arm'] = api.move_to_joints(other, arm='right')
  if stale['ok']:
    clock = api.get_robot_state()['timestamp_s']
    memory['stale_execution'] = api.execute_trajectory(stale['trajectory'])
    memory['stale_no_native_action'] = api.get_robot_state()['timestamp_s'] == clock
  state = api.get_robot_state()
  impossible = state['arms']['left']['end_effector_pose']
  impossible['position'] = [100.0, 100.0, 100.0]
  clock = state['timestamp_s']
  memory['unreachable_plan'] = plan_summary(api.plan_motion(impossible, arm='left', strategy={'trajectory_planner': 'curobo'}))
  memory['unreachable_no_native_action'] = api.get_robot_state()['timestamp_s'] == clock
  state = api.get_robot_state()
  if state['embodiment'] == 'pal_tiago_dual':
    torso = state['joint_positions']['torso_lift_joint']
    high = api.knowledge('robot_profile')['joints']['torso_lift_joint']['control_limits'][1]
    memory['torso_move'] = api.move_torso(torso + 0.02 if torso + 0.02 <= high else torso - 0.02)
    memory['torso_reset'] = api.reset_torso()
  else:
    memory['torso_applicability'] = api.move_torso(0.0)
  memory['empty_close'] = api.close_gripper(arm='left', max_steps=250)
  memory['empty_open'] = api.open_gripper(arm='left')
  memory['set_gripper'] = api.set_gripper(1.0, arm='right')
  memory['set_grippers'] = api.set_grippers({'left': 1.0, 'right': 1.0})
  base = api.get_base_pose()
  goal = None
  memory['navigation_candidates'] = []
  for distance in [0.25, 0.18, 0.4] if state['embodiment'] == 'g1_dex3' else [0.08, 0.06, 0.12, 0.18]:
    for offset in [0.0, math.pi / 2.0, -math.pi / 2.0, math.pi]:
      candidate = [base[0] + distance * math.cos(base[2] + offset), base[1] + distance * math.sin(base[2] + offset), base[2]]
      route = api.plan_navigation(candidate[:2])
      memory['navigation_candidates'].append({'goal': candidate, 'plan': route})
      if route['route_exists'] and route['snap_distance_m'] <= 0.015:
        goal = candidate
        break
    if goal is not None:
      break
  if goal is not None:
    memory['navigation'] = api.navigate_to_pose(goal[0], goal[1], goal[2], tolerance_m=0.1 if state['embodiment'] == 'g1_dex3' else 0.015)
  else:
    memory['navigation'] = {'ok': False, 'reason': 'no exact reachable test route'}
  memory['base_free'] = api.base_pose_is_free(base[0], base[1])
  clock = api.get_robot_state()['timestamp_s']
  memory['blocked_navigation'] = api.navigate_to_pose(100.0, 100.0, 0.0)
  memory['blocked_navigation_no_action'] = api.get_robot_state()['timestamp_s'] == clock
  memory['base_after'] = api.get_base_pose()
  memory['base_displacement_m'] = math.hypot(memory['base_after'][0] - base[0], memory['base_after'][1] - base[1])
  memory['final_state'] = api.get_robot_state()
  api.mark('functional_alignment_native_tools_closed')

def held_arms(value):
  contacts = value.get('held_by') or value.get('hand_contacts', [])
  return [arm for arm in ['left', 'right'] if any((arm in str(link) for link in contacts))]

def pose_frame(position, quaternion):
  w, x, y, z = quaternion
  result = np.eye(4)
  result[:3, :3] = np.asarray([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
  result[:3, 3] = position
  return result

def measured_tote_grips(tote, state):
  xyzw = tote['quaternion_xyzw']
  inverse = np.linalg.inv(pose_frame(tote['position'], [xyzw[3], xyzw[0], xyzw[1], xyzw[2]]))
  result = {}
  for arm in ['left', 'right']:
    tcp = state['arms'][arm]['end_effector_pose']
    result[arm] = (inverse @ pose_frame(tcp['position'], tcp['quaternion_wxyz'])).tolist()
  return result

def grip_relation_errors(before, after):
  errors = {}
  for arm in ['left', 'right']:
    original, current = (np.asarray(before[arm]), np.asarray(after[arm]))
    cosine = (float(np.sum(np.diag(current[:3, :3] @ original[:3, :3].T))) - 1.0) * 0.5
    errors[arm] = {'translation_m': float(np.linalg.norm(current[:3, 3] - original[:3, 3])), 'rotation_rad': math.acos(max(-1.0, min(1.0, cosine)))}
  return errors

def carried_geometry_evidence(summary, identity, expected_products):
  attachments = summary.get('attachments', [])
  tote = [row for row in attachments if row['object_id'] == identity]
  cargo = [row for row in attachments if row.get('contained_by') == identity]
  actual = {row['object_id'] for row in cargo if row.get('sphere_count', 0) > 0}
  missing = sorted(set(expected_products) - actual)
  shared = bool(tote and tote[0].get('sphere_count', 0) > 0 and all((arm in tote[0].get('arms', []) for arm in ['left', 'right'])))
  return {'native_containment_source': 'frozen_native_containment_predicate_at_measured_poses', 'expected_product_ids': list(expected_products), 'attached_product_ids': sorted(actual), 'missing_geometry_ids': missing, 'shared_tote_geometry': shared, 'complete': bool(shared and (not missing)), 'rigid_follow_is_a_planning_assumption': True, 'native_grasp_verified_claimed': False}

def native_clock_packet(observation, state, include_snapshot):
  clock = observation.get('world_fact', {}).get('clock', {})
  tick = observation.get('physics_tick')
  time = observation.get('sim_time')
  rate = clock.get('physics_hz')
  if clock.get('source') != 'native_physics_tick_over_frozen_rate' or not isinstance(tick, int) or isinstance(tick, bool) or (tick < 0) or (not isinstance(rate, (int, float))) or (not math.isfinite(rate)) or (rate <= 0.0) or (not isinstance(time, (int, float))) or (not math.isfinite(time)) or (time != tick / float(rate)):
    raise ValueError('native stability window requires canonical observed physics_tick/sim_time and frozen rate')
  engine = state['timestamp_s']
  packet = {'physics_tick': tick, 'sim_time': time, 'physics_hz': rate, 'sample_id': observation.get('sample_id'), 'clock_provenance': clock, 'engine_robot_state_timestamp_s': engine}
  if include_snapshot:
    packet.update(native_observation=observation, native_robot_state=state)
  return packet

def native_observation_clock(api):
  return native_clock_packet(api.observe(), api.get_robot_state(), False)

def native_observation_clock_snapshot(api):
  return native_clock_packet(api.observe(), api.get_robot_state(), True)

def wait_native_stability_window(api, memory, label, seconds):
  return wait_native_stability_window_observed(api, memory, label, seconds, None)

def wait_native_stability_window_observed(api, memory, label, seconds, sample_observer):
  row = {'label': label, 'required_sim_seconds': seconds, 'complete': False, 'clock_basis': 'observed native physics_tick and canonical sim_time; engine clock retained separately'}
  memory.setdefault('combination_stability_windows', []).append(row)
  start = native_observation_clock(api)
  row['observed_start'] = start
  duration = api.get_controller_metadata()['duration']
  rate = start['physics_hz']
  quantum = duration.get('quantum_seconds')
  if quantum is None:
    control_hz = duration.get('control_hz')
    if not isinstance(control_hz, (int, float)) or not math.isfinite(control_hz) or control_hz <= 0.0:
      raise ValueError('native stability window requires measured action quantum/control_hz')
    quantum = 1.0 / control_hz
  maximum = duration['maximum_seconds']
  if not isinstance(quantum, (int, float)) or not math.isfinite(quantum) or quantum <= 0.0 or (not math.isclose(quantum, 1.0 / rate, rel_tol=0.0, abs_tol=1e-12)) or (not isinstance(maximum, (int, float))) or (not math.isfinite(maximum)) or (maximum < quantum) or (not math.isfinite(seconds)) or (seconds < 0.5):
    raise ValueError('invalid native stability duration contract or native tick-rate mismatch')
  total_ticks = int(math.ceil(seconds * rate))
  chunk_ticks = int(math.floor(maximum * rate + 1e-09))
  if sample_observer is not None:
    chunk_ticks = min(chunk_ticks, max(1, int(math.floor(0.05 * rate + 1e-09))))
    row['maximum_observed_sample_gap_seconds'] = chunk_ticks / rate
  row.update(quantum_seconds=quantum, requested_native_ticks=total_ticks, requested_sim_seconds=total_ticks / rate)
  remaining = total_ticks
  commands = 0
  for index in range(int(math.ceil(total_ticks / chunk_ticks))):
    ticks = min(remaining, chunk_ticks)
    api.command({'hold_ticks': ticks})
    remaining -= ticks
    commands += 1
    if sample_observer is not None:
      sample_observer()
  end = native_observation_clock(api)
  actual_ticks = end['physics_tick'] - start['physics_tick']
  row.update(native_command_count=commands, observed_end=end, observed_native_ticks=actual_ticks, observed_sim_seconds=end['sim_time'] - start['sim_time'], observed_duration_from_native_ticks_s=actual_ticks / rate, engine_elapsed_seconds=end['engine_robot_state_timestamp_s'] - start['engine_robot_state_timestamp_s'])
  if end['physics_hz'] != rate or actual_ticks != total_ticks or actual_ticks / rate < seconds:
    raise ValueError('native observed stability window did not advance by its declared physical ticks and duration')
  row['complete'] = True
'Inactive versioned consumer for one action per root-local request token.'

def restore_for_pending_pick(api, memory, status):
  if status.get('protocol') not in ['native_rest_preparation_v1', 'loaded_tote_tools_v1']:
    return False
  request = status.get('request')
  if status.get('status') != 'running' or request is None or (not request.get('requires_action')):
    return False
  if request.get('schema') != 'fede.native_controller.rest_preparation_request.v1' or request.get('protocol') != status['protocol'] or request.get('joint_goal_space') != 'measured_joint_position' or (request.get('action', {}).get('method') != 'move_synchronized') or (request['action'].get('strategy') != {'trajectory_planner': 'curobo'}):
    raise ValueError('unsupported native rest preparation request schema')
  token = request['token']
  if not isinstance(token, str) or not token.startswith(status['protocol'] + ':'):
    raise ValueError('invalid root-local native rest request token')
  history = memory.setdefault('root_local_pick_rest_recoveries', {})
  if token in history:
    if history[token].get('status') != 'restored':
      raise ValueError('rest recovery already failed or is uncertain for this token')
    return False
  row = {'status': 'started', 'attempts': 1, 'request': request, 'goal_space': 'measured_joint_position', 'native_body_pose_write': False}
  history[token] = row
  try:
    before = api.get_robot_state()
    if before['embodiment'] != 'g1_dex3' or before['timestamp_s'] < request['requested_time_s']:
      raise ValueError('native rest request does not match current G1 timeline')
    targets = {side: list(request['joint_goals'][side]) for side in ['left', 'right']}
    for side in targets:
      if request['joint_names'][side] != before['arms'][side]['joint_names']:
        raise ValueError('native rest request joint names differ from current robot')
    duration = api.get_controller_metadata()['duration']
    quantum = duration.get('quantum_seconds') or 1.0 / duration['control_hz']
    dt = quantum * max(1, round(0.04 / quantum))
    maximum_steps = min(request['action']['maximum_steps'], int(math.floor(request['action']['maximum_sim_seconds'] / dt)))
    row.update(request_clock_s=before['timestamp_s'], dt_s=dt, maximum_steps=maximum_steps, measured_joint_goals=targets)
    result = api.move_synchronized(targets, tolerance=request['action']['tolerance_rad'], max_steps=maximum_steps, strategy={'trajectory_planner': 'curobo', 'dt_s': dt})
    row['execution'] = result
    if result.get('ok') is not True:
      raise ValueError('native collision-aware rest recovery did not converge')
    fresh = api.get_robot_state()
    errors = {side: max((abs(a - b) for a, b in zip(fresh['arms'][side]['joint_positions'], targets[side]))) for side in targets}
    row.update(fresh_clock_s=fresh['timestamp_s'], actual_joint_errors_rad=errors)
    if fresh['timestamp_s'] < before['timestamp_s'] or max(errors.values()) > request['action']['tolerance_rad']:
      raise ValueError('fresh measured native rest recovery not verified')
    row['status'] = 'restored'
    return True
  except Exception:
    row['status'] = 'failed_or_uncertain'
    raise
'Inactive TaskProgram fragment; np/math are supplied by the real compiler.\n\nApproach uses the existing collision-aware planner/executor. Contact lowering\nis explicitly native contact motion, never advertised as collision-free.\nThis fragment stops at support; the original source release/withdraw suffix\nmust run before verify_loaded_return_release. It never sets an object state.\n'

def loaded_abs(values):
  return np.maximum(values, -values)

def loaded_frame(position, xyzw):
  q = np.asarray(xyzw, dtype=float)
  p = np.asarray(position, dtype=float)
  if q.shape != (4,) or p.shape != (3,) or (not all(np.isfinite(q))) or (not all(np.isfinite(p))) or (abs(float(q @ q) - 1.0) > 1e-05):
    raise ValueError('invalid actual native rigid pose')
  x, y, z, w = q
  frame = np.eye(4)
  frame[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
  frame[:3, 3] = p
  return frame

def loaded_tcp_frame(state, side):
  pose = state['arms'][side]['end_effector_pose']
  q = pose['quaternion_wxyz']
  return loaded_frame(pose['position'], [q[1], q[2], q[3], q[0]])

def loaded_angle(first, second):
  return math.acos(max(-1.0, min(1.0, float((np.sum(np.diag(first.T @ second)) - 1.0) * 0.5))))

def loaded_native_command(profile, seconds, targets):
  command = {'seconds': seconds}
  if targets is not None:
    command['arm_targets'] = targets
  if profile['id'] == 'g1_dex3':
    command['base_velocity'] = [0.0, 0.0, 0.0]
  else:
    command['joint_velocities'] = {name: 0.0 for name, row in profile['joints'].items() if row.get('control') == 'velocity'}
  return command

def loaded_stop(api, log, state, reason):
  log['abort'] = {'reason': reason, 'no_further_descent': True, 'native_timestamp_s': state.get('timestamp_s') if state else None}
  if state is not None:
    targets = {side: list(state['arms'][side]['joint_positions']) for side in ['left', 'right']}
    try:
      api.command(loaded_native_command(log['profile'], log['quantum_s'], targets))
      log['abort']['measured_bilateral_relief_command_sent'] = True
    except Exception:
      log['abort']['measured_bilateral_relief_command_failed_or_uncertain'] = True
      raise
  raise ValueError('loaded return stopped: ' + reason)

def loaded_force_policy(robot):
  if robot == 'g1_dex3':
    return {'robot': robot, 'peak_stop_n': 50.0, 'source': 'fede.eal.g1_finger_preload.GentleRimClosure.peak_stop_n', 'scope': 'existing per-object per-native-step normal peak'}
  if robot == 'pal_tiago_dual':
    return {'robot': robot, 'peak_stop_n': None, 'source': 'tiago_exchange_program._place and TiagoPhasePolicy native contact guards', 'unsupported': 'no_original_scalar_force_cap', 'inherited_guards': 'source motor efforts/limits, contact pose envelope, physics validity, first-support stop'}
  raise ValueError('unsupported loaded-return embodiment')

def loaded_actual(api, log, require_custody):
  observation = api.observe()
  state = api.get_robot_state()
  return loaded_actual_snapshot(api, log, observation, state, require_custody)

def loaded_actual_snapshot(api, log, observation, state, require_custody):
  world = observation['world_fact']
  if world.get('physics_valid') is not True or world.get('robot_fallen') is not False:
    loaded_stop(api, log, state, 'native physics invalid or robot fallen')
  if state['embodiment'] != log['profile']['id']:
    loaded_stop(api, log, state, 'embodiment changed')
  tote = world['tote_exchange']['bins'][log['tote_id']]
  actual = loaded_frame(tote['position'], tote['quaternion_xyzw'])
  linear = np.asarray(tote['linear_velocity'], dtype=float)
  if linear.shape != (3,) or not all(np.isfinite(linear)):
    loaded_stop(api, log, state, 'native linear velocity shape or finiteness invalid')
  if log['phase'] in ['contact_return', 'support_observed'] and loaded_angle(actual[:3, :3], np.asarray(log['initial_object_reference'])[:3, :3]) > 0.04:
    loaded_stop(api, log, state, 'cargo orientation exceeds original fixed return guard')
  products = {**world['tote_exchange'].get('products', {}), **world.get('inventory_products', {})}
  if any((identity not in products for identity in log['cargo_ids'][1:])):
    loaded_stop(api, log, state, 'expected contained cargo lost actual native body readback')
  log['latest_cargo_frames'] = {identity: loaded_frame(products[identity]['position'], products[identity]['quaternion_xyzw']).tolist() for identity in log['cargo_ids'][1:]}
  velocity = np.asarray(tote['angular_velocity'], dtype=float)
  if velocity.shape != (3,) or not all(np.isfinite(velocity)) or float(np.linalg.norm(velocity)) > 0.5:
    loaded_stop(api, log, state, 'cargo angular velocity exceeds original return stop bound')
  force = world.get('native_hand_object_contact', {})
  tick = observation['physics_tick']
  if force.get('schema') != 'fede.eal.native_hand_contact_window.v1' or force.get('source') != 'already_copied_PhysX_contact_report_journal_rows' or force.get('available') is not True or force.get('invalid_reasons') or (force.get('physics_tick_end') != tick) or (force.get('native_steps', 0) <= 0) or (log['tote_id'] not in force.get('tracked_objects', {})):
    loaded_stop(api, log, state, 'native force window missing, stale or invalid')
  tracked = force.get('tracked_robot_links', {})
  if any((not any((name.startswith(side + '_') or 'gripper_' + side in name for name in tracked)) for side in ['left', 'right'])):
    loaded_stop(api, log, state, 'force window does not track both source hands')
  peaks = {}
  for row in force.get('pairs', []):
    if row['object_id'] not in log['cargo_ids']:
      continue
    for key in ['normal_mean_n', 'normal_peak_step_n', 'friction_mean_n', 'friction_peak_step_n']:
      if not math.isfinite(float(row[key])) or row[key] < 0.0:
        loaded_stop(api, log, state, 'nonfinite or negative native contact force')
    peaks[row['object_id']] = max(peaks.get(row['object_id'], 0.0), row['normal_peak_step_n'])
  cap = log['force_policy']['peak_stop_n']
  if cap is not None and max(peaks.values(), default=0.0) > cap:
    loaded_stop(api, log, state, 'existing source per-object force peak stop')
  log['force_samples'].append({'physics_tick': tick, 'native_timestamp_s': state['timestamp_s'], 'peak_per_object_n': peaks, 'peak_stop_n': cap, 'available': True, 'window_start_tick': force.get('physics_tick_start'), 'window_end_tick': force['physics_tick_end'], 'pairs': force.get('pairs', []), 'source': force['source']})
  arms = {side for side in ['left', 'right'] if any((side in str(x) for x in tote['held_by']))}
  if require_custody and tote.get('support_id') is None and (arms != {'left', 'right'}):
    loaded_stop(api, log, state, 'bilateral native custody lost before support')
  return (observation, state, tote, actual)

def loaded_relation_guard(api, log, state, actual):
  relations = {}
  for side in ['left', 'right']:
    current = np.linalg.inv(actual) @ loaded_tcp_frame(state, side)
    original = np.asarray(log['object_from_tcp'][side])
    position = float(np.linalg.norm(current[:3, 3] - original[:3, 3]))
    angle = loaded_angle(current[:3, :3], original[:3, :3])
    relations[side] = {'translation_m': position, 'rotation_rad': angle}
    if position > 0.02 or angle > 0.15:
      loaded_stop(api, log, state, 'native object-to-hand relation lost')
  pair = np.linalg.inv(loaded_tcp_frame(state, 'left')) @ loaded_tcp_frame(state, 'right')
  original = np.asarray(log['left_from_right_tcp'])
  if float(np.linalg.norm(pair[:3, 3] - original[:3, 3])) > 0.01 or loaded_angle(pair[:3, :3], original[:3, :3]) > 0.1:
    loaded_stop(api, log, state, 'original bilateral relative-grasp guard failed')
  log['latest_grasp_relation_errors'] = relations
  for identity, reference in log.get('cargo_from_left_tcp', {}).items():
    expected = loaded_tcp_frame(state, 'left') @ np.asarray(reference)
    measured = np.asarray(log['latest_cargo_frames'][identity])
    if float(np.linalg.norm(expected[:3, 3] - measured[:3, 3])) > 0.02 or loaded_angle(expected[:3, :3], measured[:3, :3]) > 0.15:
      loaded_stop(api, log, state, 'contained cargo lost original attachment-follow bound')

def loaded_goals(log, reference):
  result = {}
  for side in ['left', 'right']:
    tcp = reference @ np.asarray(log['object_from_tcp'][side])
    result[side] = {'position': tcp[:3, 3].tolist(), 'rotation': tcp[:3, :3].tolist()}
  return result

def loaded_matrix_quaternion(rotation):
  r = np.asarray(rotation, dtype=float)
  if r.shape != (3, 3) or not np.allclose(r.T @ r, np.eye(3), atol=1e-06, rtol=0.0) or abs(float(np.dot(np.cross(r[:, 0], r[:, 1]), r[:, 2])) - 1.0) > 1e-06:
    raise ValueError('planner pose rotation is not rigid')
  trace = float(np.sum(np.diag(r)))
  if trace > 0.0:
    s = math.sqrt(trace + 1.0) * 2.0
    q = np.array([0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s])
  elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
    s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
    q = np.array([(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s])
  elif r[1, 1] >= r[2, 2]:
    s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
    q = np.array([(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s])
  else:
    s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
    q = np.array([(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s])
  return (q / np.linalg.norm(q)).tolist()

def loaded_planner_goals(log, reference):
  return {side: {'position': target['position'], 'quaternion_wxyz': loaded_matrix_quaternion(target['rotation']), 'frame': 'world'} for side, target in loaded_goals(log, reference).items()}

def loaded_return_begin(api, memory, handoff):
  if handoff.get('schema') != 'fede.native_controller.loaded_tote_tools_handoff.v1' or handoff.get('protocol') != 'loaded_tote_tools_v1' or (not handoff.get('token')) or (not handoff.get('original_support_id')) or (not handoff.get('expected_product_ids')):
    raise ValueError('loaded return requires explicit host-captured short-protocol handoff')
  if memory.get('loaded_guarded_return') is not None:
    raise ValueError('loaded return token may not be replayed')
  profile = api.knowledge('robot_profile')
  contract = api.get_controller_metadata()['duration']
  quantum = contract['quantum_seconds']
  dt = quantum * max(1, round(0.04 / quantum))
  if not 0 < dt <= contract['maximum_seconds']:
    raise ValueError('source contact period does not fit native contract')
  initial = handoff['initial_tote']
  if initial.get('support_id') != handoff['original_support_id']:
    raise ValueError('host original support identity mismatch')
  log = {'schema': 'fede.inactive_loaded_tote_guarded_return.v1', 'profile': profile, 'tote_id': handoff['tote_id'], 'physical_episode_id': handoff.get('physical_episode_id'), 'root_identity_source': 'actual worker metadata or final root seal, never synthesized', 'token': handoff['token'], 'original_support_id': handoff['original_support_id'], 'initial_tote': initial, 'cargo_ids': [handoff['tote_id'], *handoff['expected_product_ids']], 'quantum_s': quantum, 'dt_s': dt, 'requested_period_s': 0.04, 'duration_contract': dict(contract), 'motor_step_limit_rad': min(0.02, 0.15 * dt) if profile['id'] == 'g1_dex3' else 0.02, 'motor_step_source': 'min(v8_return.02, G1ToteGraspProbe.arm_slew_rad_s.15*actual_dt_s)' if profile['id'] == 'g1_dex3' else 'new fixed-reference return consumer .02; native TIAGO efforts/limits/pose guards retained, not a claim of identical original contact-phase speed', 'force_policy': loaded_force_policy(profile['id']), 'force_samples': [], 'object_state_written': False, 'contact_phase_collision_free_claimed': False, 'stable_place_thresholds_changed': False, 'phase': 'approach', 'segments': [], 'contact_commands': 0, 'max_contact_commands': 900, 'max_commands_per_segment': 75, 'max_reanchors_per_reference': 3, 'source_TCP_pose_provenance': 'source_FK_from_actual_native_joints_and_base', 'native_object_pose_provenance': 'actual_PhysX_body_readback'}
  memory['loaded_guarded_return'] = log
  observation, state, tote, actual = loaded_actual(api, log, True)
  original = loaded_frame(initial['position'], initial['quaternion_xyzw'])
  height = float(actual[2, 3] - original[2, 3])
  if tote.get('support_id') is not None or height < 0.07:
    loaded_stop(api, log, state, 'source pickup has not established bilateral support-free >=.07m lift')
  log['initial_object_reference'] = original.tolist()
  log['object_from_tcp'] = {side: (np.linalg.inv(actual) @ loaded_tcp_frame(state, side)).tolist() for side in ['left', 'right']}
  log['cargo_from_left_tcp'] = {identity: (np.linalg.inv(loaded_tcp_frame(state, 'left')) @ np.asarray(frame)).tolist() for identity, frame in log['latest_cargo_frames'].items()}
  log['left_from_right_tcp'] = (np.linalg.inv(loaded_tcp_frame(state, 'left')) @ loaded_tcp_frame(state, 'right')).tolist()
  reference = original.copy()
  reference[2, 3] += height
  log['approach_object_reference'] = reference.tolist()
  log['approach_clearance_source'] = 'current measured support-free lift height, preserved over original support'
  planned = api.plan_synchronized_motion(loaded_planner_goals(log, reference), strategy={'trajectory_planner': 'curobo'})
  log['approach_plan'] = planned
  if planned.get('ok') is not True or planned.get('collision_aware') is not True:
    loaded_stop(api, log, state, 'collision-aware return approach refused')
  trajectory = planned['trajectory']
  context = trajectory.get('planning_context', {})
  attachments = context.get('attachments', [])
  matching_tote = [x for x in attachments if x.get('object_id') == log['tote_id']]
  tote_attachment = matching_tote[0] if len(matching_tote) == 1 else {}
  goods = {x['object_id'] for x in attachments if x.get('contained_by') == log['tote_id'] and x.get('spheres')}
  manifest = api.knowledge('native_manifest')
  support = manifest.get('regions', {}).get(log['original_support_id'], {})
  support_path = support.get('support_prim_path', support.get('prim_path'))
  if log['original_support_id'].startswith('external_contact:'):
    support_path = log['original_support_id'].split(':', 1)[1]
  retained_support = bool(support_path and any((row['name'] == support_path or row['name'].startswith(support_path + '/') or support_path.startswith(row['name'] + '/') for row in context.get('scene', []))))
  log['support_collider_retained_in_approach'] = {'path': support_path, 'retained': retained_support}
  if set(tote_attachment.get('arms', [])) != {'left', 'right'} or not tote_attachment.get('spheres') or (not set(handoff['expected_product_ids']) <= goods) or (not retained_support):
    loaded_stop(api, log, state, 'return plan omitted real bilateral tote, contained goods or support scene')
  log['approach_execution'] = api.execute_trajectory(trajectory)
  if log['approach_execution'].get('ok') is not True:
    loaded_stop(api, log, state, 'return approach execution failed')
  observation, state, tote, actual = loaded_actual(api, log, True)
  loaded_relation_guard(api, log, state, actual)
  if tote.get('support_id') is not None or float(np.linalg.norm(actual[:3, 3] - reference[:3, 3])) > 0.004 or loaded_angle(actual[:3, :3], reference[:3, :3]) > 0.04:
    loaded_stop(api, log, state, 'issued approach is not a measured converged clearance')
  log.update(phase='contact_return', current_object_reference=reference.tolist(), segment=None, reanchors=0, reference_offsets=None)
  return log

def loaded_return_contact_step(api, memory):
  log = memory['loaded_guarded_return']
  if log['phase'] != 'contact_return':
    raise ValueError('contact lowering is not active')
  observation, state, tote, actual = loaded_actual(api, log, True)
  if tote.get('support_id') is not None:
    if tote['support_id'] != log['original_support_id']:
      loaded_stop(api, log, state, 'unexpected support contact')
    original = np.asarray(log['initial_object_reference'])
    if abs(float(actual[2, 3] - original[2, 3])) > 0.02 or loaded_angle(actual[:3, :3], original[:3, :3]) > 0.04:
      loaded_stop(api, log, state, 'support outside original height/pose guard')
    targets = {side: list(state['arms'][side]['joint_positions']) for side in ['left', 'right']}
    api.command(loaded_native_command(log['profile'], log['quantum_s'], targets))
    log.update(phase='support_observed', first_support_tick=observation['physics_tick'], first_support_tote=tote, needs_original_source_release=True, no_further_descent=True)
    return {'status': 'support_observed', 'needs_original_source_release': True, 'native_success_claimed': False}
  loaded_relation_guard(api, log, state, actual)
  original = np.asarray(log['initial_object_reference'])
  if actual[2, 3] < original[2, 3] - 0.02:
    loaded_stop(api, log, state, 'passed original support height without native support')
  if log['contact_commands'] >= log['max_contact_commands']:
    loaded_stop(api, log, state, 'original bounded return command budget exhausted')
  names = {side: log['profile']['joint_groups'][side + '_arm'] for side in ['left', 'right']}
  measured = {side: np.asarray([state['joint_positions'][n] for n in names[side]]) for side in names}
  references = observation['world_fact']['controller_state']['position_targets']
  previous = {side: np.asarray([references[n] for n in names[side]]) for side in names}
  if log['reference_offsets'] is None:
    offsets = {side: previous[side] - measured[side] for side in names}
    if any((float(np.max(loaded_abs(x))) > 0.15 for x in offsets.values())):
      loaded_stop(api, log, state, 'initial source motor-reference offset exceeds original reserve')
    log['reference_offsets'] = {side: x.tolist() for side, x in offsets.items()}
  segment = log['segment']
  if segment is not None:
    cursor = np.asarray(log['current_object_reference'])
    target_frames = {side: cursor @ np.asarray(log['object_from_tcp'][side]) for side in names}
    joint_ok = all((float(np.max(loaded_abs(np.asarray(segment['encoder_goal'][side]) - measured[side]))) <= 0.004 for side in names))
    pose_ok = float(np.linalg.norm(actual[:3, 3] - cursor[:3, 3])) <= 0.004 and loaded_angle(actual[:3, :3], cursor[:3, :3]) <= 0.04 and all((float(np.linalg.norm(loaded_tcp_frame(state, side)[:3, 3] - target_frames[side][:3, 3])) <= 0.003 and loaded_angle(loaded_tcp_frame(state, side)[:3, :3], target_frames[side][:3, :3]) <= 0.04 for side in names))
    if segment['commands'] > 0 and joint_ok and pose_ok:
      segment['settled'] = True
      log['segment'], log['reanchors'] = (None, 0)
    elif segment['commands'] >= 5 and joint_ok and (not pose_ok):
      segment['same_absolute_object_reference_reanchor'] = True
      log['segment'] = None
      log['reanchors'] += 1
      if log['reanchors'] > 3:
        loaded_stop(api, log, state, 'fixed absolute reference did not converge after original bounded reanchors')
    elif segment['commands'] >= 75:
      loaded_stop(api, log, state, 'fixed bilateral encoder segment did not converge')
  if log['segment'] is None:
    cursor = np.asarray(log['current_object_reference']).copy()
    if log['reanchors'] == 0:
      delta = original[:3, 3] - cursor[:3, 3]
      cursor[:3, 3] += delta * min(1.0, 0.002 / max(float(np.linalg.norm(delta)), 1e-09))
      cursor[:3, :3] = original[:3, :3]
    kwargs = {'max_nfev': 150, 'seed_joints': {n: float(state['joint_positions'][n]) for side in names for n in names[side]}}
    if log['profile']['id'] == 'pal_tiago_dual':
      kwargs['joint_limit_reserve'] = {n: [0.02, 0.02] for side in names for n in names[side]}
    solved = api.solve_ik(loaded_goals(log, cursor), **kwargs)
    quality = solved['quality']
    if quality.get('converged') is not True or set(quality.get('position_errors_m', {})) != {'left', 'right'} or set(quality.get('rotation_errors_rad', {})) != {'left', 'right'} or any((not math.isfinite(float(x)) for x in [*quality['position_errors_m'].values(), *quality['rotation_errors_rad'].values()])) or (max(quality['position_errors_m'].values()) > 0.003) or (max(quality['rotation_errors_rad'].values()) > 0.04):
      loaded_stop(api, log, state, 'strict bilateral source IK refused contact reference')
    for side in names:
      goal = np.asarray([solved['joint_positions'][n] for n in names[side]])
      limits = np.asarray([log['profile']['joints'][n]['control_limits'] for n in names[side]])
      if not all(np.isfinite(goal)) or np.any(goal < limits[:, 0]) or np.any(goal > limits[:, 1]):
        loaded_stop(api, log, state, 'source IK encoder goal outside original native limits')
    segment = {'object_reference': cursor.tolist(), 'encoder_goal': {side: [solved['joint_positions'][n] for n in names[side]] for side in names}, 'commands': 0, 'settled': False, 'quality': quality}
    log['segments'].append(segment)
    log['segment'], log['current_object_reference'] = (segment, cursor.tolist())
  segment = log['segment']
  motors = {}
  for side in names:
    goal = np.asarray(segment['encoder_goal'][side])
    offsets = np.clip(np.asarray(log['reference_offsets'][side]) + 0.6 * (goal - measured[side]) * log['dt_s'], -0.15, 0.15)
    motor = previous[side] + np.clip(goal + offsets - previous[side], -log['motor_step_limit_rad'], log['motor_step_limit_rad'])
    limits = np.asarray([log['profile']['joints'][n]['control_limits'] for n in names[side]])
    if not all(np.isfinite(motor)) or np.any(motor < limits[:, 0]) or np.any(motor > limits[:, 1]):
      loaded_stop(api, log, state, 'source native motor limit reached')
    motors[side] = motor.tolist()
    log['reference_offsets'][side] = offsets.tolist()
  api.command(loaded_native_command(log['profile'], log['dt_s'], motors))
  segment['commands'] += 1
  log['contact_commands'] += 1
  return {'status': 'contact_step_issued', 'converged': False, 'contact_phase_collision_free': False}

def loaded_return_until_support(api, memory):
  for count in range(901):
    result = loaded_return_contact_step(api, memory)
    if result['status'] == 'support_observed':
      return result
  raise ValueError('bounded loaded return did not reach native support')

def verify_loaded_return_release(api, memory):
  log = memory['loaded_guarded_return']
  if log['phase'] != 'support_observed' or not log.get('needs_original_source_release'):
    raise ValueError('source release verification requires first native support boundary')
  samples = []
  for label, seconds in [('settle_before_first_sample', 1.0), ('between_stability_samples', 0.5)]:
    start_clock = native_observation_clock_snapshot(api)
    loaded_actual_snapshot(api, log, start_clock['native_observation'], start_clock['native_robot_state'], False)
    start = start_clock['physics_tick']
    hz = start_clock['physics_hz']
    duration = log['duration_contract']
    maximum_seconds = duration['maximum_seconds']
    if not math.isclose(duration['quantum_seconds'], 1.0 / hz, rel_tol=0.0, abs_tol=1e-12) or not math.isfinite(maximum_seconds) or maximum_seconds <= 0.0:
      loaded_stop(api, log, start_clock['native_robot_state'], 'native clock rate/quantum or published duration mismatch')
    ticks = max(1, int(math.ceil(seconds * hz - 1e-09)))
    done = 0
    maximum = int(math.floor(maximum_seconds * hz + 1e-09))
    if maximum < 1:
      loaded_stop(api, log, start_clock['native_robot_state'], 'published maximum cannot fit one physical tick')
    while done < ticks:
      step = min(maximum, ticks - done)
      api.command(loaded_native_command(log['profile'], step / hz, None))
      done += step
    end_clock = native_observation_clock_snapshot(api)
    observation, state, tote, actual = loaded_actual_snapshot(api, log, end_clock['native_observation'], end_clock['native_robot_state'], False)
    if end_clock['physics_hz'] != hz or observation['physics_tick'] - start != ticks or ticks / hz < seconds:
      loaded_stop(api, log, state, 'stability window native tick count mismatch')
    if tote['support_id'] != log['original_support_id'] or tote['held_by']:
      loaded_stop(api, log, state, 'original support or complete hand separation not established')
    if float(np.linalg.norm(tote['linear_velocity'])) > 0.02 or float(np.linalg.norm(tote['angular_velocity'])) > 0.1:
      loaded_stop(api, log, state, 'original native stable velocity thresholds not met')
    samples.append({'label': label, 'tote': tote, 'physics_tick': observation['physics_tick'], 'frame': actual.tolist()})
    log.setdefault('release_clock_windows', []).append({'label': label, 'start': {key: value for key, value in start_clock.items() if key not in ['native_observation', 'native_robot_state']}, 'end': {key: value for key, value in end_clock.items() if key not in ['native_observation', 'native_robot_state']}, 'physical_ticks': ticks, 'physical_seconds': ticks / hz, 'maximum_chunk_seconds': maximum / hz})
  first, second = [np.asarray(row['frame']) for row in samples]
  stable = float(np.linalg.norm(first[:3, 3] - second[:3, 3])) <= 0.003 and loaded_angle(first[:3, :3], second[:3, :3]) <= 0.02
  log['release_samples'] = samples
  log['stable_original_support_release'] = stable
  if not stable:
    loaded_stop(api, log, state, 'original stable placement displacement/rotation thresholds not met')
  log.update(phase='released_stable', needs_original_source_release=False)
  return {'stable_placement': True, 'original_task_success_claimed': False}

def stable_short_pickup(api, memory, identity, initial):
  contract = memory['combination_source_pickup_handoff'].get('pickup_action_contract', {})
  expected = {'revision': 'tiago_loaded_tools_0105m_authority_v3', 'qualification_lift_target_m': 0.105, 'qualification_lift_target_kind': 'source_recipe_tcp_height_offset', 'required_actual_tote_lift_m': 0.07, 'qualification_lift_torso_target_m': 0.3465, 'qualification_lift_ik_trust_region_rad': 0.06, 'qualification_lift_joint_limit_reserve': {'arm_left_5_joint': [0.0, 0.15]}}
  if any(contract.get(k) != v for k, v in expected.items()):
    raise ValueError('explicit TIAGO short pickup action contract missing')
  loaded_frame(initial['position'], initial['quaternion_xyzw'])
  settling = {'status': 'settling', 'maximum_physical_seconds': 5.0,
    'required_consecutive_seconds': 0.5, 'maximum_sample_gap_seconds': 0.05,
    'hold_action': 'hold_ticks only; retain the already applied source joint targets',
    'native_task_success_claimed': False, 'windows': []}
  memory['combination_pickup_settling'] = settling
  memory.pop('combination_pickup_stability', None)
  try:
    origin = native_observation_clock_snapshot(api)
  except ValueError as exc:
    settling.update(status='invalid_native_clock', exit_reasons=[str(exc)])
    raise
  start_tick, hz = origin['physics_tick'], origin['physics_hz']
  settling['observed_start'] = {k: v for k, v in origin.items()
    if k not in ['native_observation', 'native_robot_state']}
  settling['maximum_physics_ticks'] = int(math.ceil(5.0 * hz))
  window = None
  def inspect(snapshot):
    observation = snapshot['native_observation']
    world = observation['world_fact']
    tote = world['tote_exchange']['bins'][identity]
    frame = loaded_frame(tote['position'], tote['quaternion_xyzw'])
    linear = np.asarray(tote['linear_velocity'], dtype=float)
    angular = np.asarray(tote['angular_velocity'], dtype=float)
    arms = held_arms(tote)
    lift = float(tote['position'][2] - initial['position'][2])
    clock = {k: v for k, v in snapshot.items()
      if k not in ['native_observation', 'native_robot_state']}
    finite = bool(linear.shape == (3,) and angular.shape == (3,)
      and np.all(np.isfinite(linear)) and np.all(np.isfinite(angular)))
    row = {'clock': clock, 'tote': tote, 'held_arms': arms,
      'actual_lift_m': lift, 'support_id': tote.get('support_id'),
      'linear_speed_m_s': float(np.linalg.norm(linear)) if finite else None,
      'angular_speed_rad_s': float(np.linalg.norm(angular)) if finite else None,
      'conditions_passed': False, 'failure_reasons': []}
    window['samples'].append(row)
    settling['observed_end'] = clock
    settling['elapsed_physics_ticks'] = snapshot['physics_tick'] - start_tick
    settling['elapsed_physical_seconds'] = settling['elapsed_physics_ticks'] / hz
    unsafe = []
    if snapshot['physics_hz'] != hz:
      unsafe.append('native_clock_rate_changed')
    if world.get('physics_valid') is not True or world.get('robot_fallen') is not False:
      unsafe.append('native_physics_or_balance_invalid')
    if not finite:
      unsafe.append('invalid_native_velocity')
    if len(arms) != 2:
      unsafe.append('bilateral_custody_lost')
    if tote.get('support_id') is not None:
      unsafe.append('support_free_lift_lost')
    if not math.isfinite(lift) or lift < 0.07:
      unsafe.append('native_lift_below_007m')
    if unsafe:
      row['failure_reasons'] = unsafe
      window['status'] = 'unsafe_stop'
      settling.update(status='unsafe_stop', exit_reasons=unsafe)
      raise ValueError('TIAGO short pickup settling unsafe: ' + ','.join(unsafe))
    reference = window['samples'][0]['tote']
    position_delta = float(np.linalg.norm(np.asarray(tote['position']) - reference['position']))
    angle_delta = loaded_angle(loaded_frame(reference['position'], reference['quaternion_xyzw'])[:3, :3], frame[:3, :3])
    row.update(displacement_from_window_start_m=position_delta,
      rotation_from_window_start_rad=angle_delta)
    if row['linear_speed_m_s'] > 0.02:
      row['failure_reasons'].append('linear_velocity_above_002m_s')
    if row['angular_speed_rad_s'] > 0.1:
      row['failure_reasons'].append('angular_velocity_above_01rad_s')
    if position_delta > 0.003:
      row['failure_reasons'].append('position_displacement_above_0003m')
    if angle_delta > 0.02:
      row['failure_reasons'].append('rotation_displacement_above_002rad')
    row['conditions_passed'] = not row['failure_reasons']
  for attempt in range(10):
    snapshot = origin if attempt == 0 else native_observation_clock_snapshot(api)
    window = {'attempt': attempt, 'status': 'observing', 'samples': []}
    settling['windows'].append(window)
    inspect(snapshot)
    try:
      wait_native_stability_window_observed(api, memory, 'TIAGO short pickup endpoint', 0.5,
        lambda: inspect(native_observation_clock_snapshot(api)))
    except ValueError as exc:
      if settling['status'] != 'unsafe_stop':
        window['status'] = 'invalid_native_window'
        settling.update(status='invalid_native_window', exit_reasons=[str(exc)])
      raise
    samples = window['samples']
    observed_ticks = samples[-1]['clock']['physics_tick'] - samples[0]['clock']['physics_tick']
    window.update(observed_physics_ticks=observed_ticks, observed_physical_seconds=observed_ticks / hz)
    complete = bool(observed_ticks / hz >= 0.5 and all(row['conditions_passed'] for row in samples))
    window['status'] = 'stable' if complete else 'not_stable'
    memory['combination_stability_windows'][-1]['short_pickup_conditions_passed'] = complete
    if complete:
      settling['status'] = 'stable'
      memory['combination_pickup_stability'] = {
        'samples': [samples[0]['tote'], samples[-1]['tote']], 'action_contract': contract,
        'observed_consecutive_samples': len(samples), 'observed_physical_seconds': observed_ticks / hz,
        'settling_evidence_ref': 'combination_pickup_settling'}
      return None
  settling.update(status='deadline_exhausted', exit_reasons=['no_complete_qualified_05s_window_within_5s'])
  raise ValueError('TIAGO short pickup did not settle within the 5s native physical deadline')

def native_tote_combination(api, memory, public_task):
  observation = api.observe()
  contract = api.knowledge('initial_contract')
  memory['combination_public_task'] = public_task
  goal = public_task['goal']
  targets = goal.get('targets')
  identity = targets[0]['old_bin_id'] if targets else goal['old_bin_id']
  destination = targets[0]['destination_id'] if targets else goal['destination_id']
  expected_products = (targets[0] if targets else goal)['product_ids']
  initial = observation['world_fact']['tote_exchange']['bins'][identity]
  memory['combination_scope'] = 'unscored loaded pickup, actual contained-cargo 2cm tools and guarded original-support return; complete workorder/native task_success not claimed'
  memory['combination_task_success_claimed'] = False
  memory['combination_initial_world'] = observation['world_fact']['tote_exchange']
  memory['combination_initial_tote'] = initial
  memory['combination_initial_observation_clock'] = api.get_robot_state()['timestamp_s']
  memory['combination_initial_contract_available'] = bool(contract)
  memory['combination_controller_states'] = []
  protocol_contract = contract['controller_protocols']
  memory['controller_protocol_guidance'] = api.read_skill(protocol_contract['readable_skill_id'])
  guide = memory['controller_protocol_guidance']
  memory['controller_protocol_skill_usage'] = api.report_skill_usage(guide['skill_id'], guide['version'], guide['skill_hash'], 'useful', ['read frozen loaded qualification/full exchange protocol boundaries before controller construction'])
  lifted = False
  placed = False
  for index in range(12000):
    observation = api.observe()
    tote = observation['world_fact']['tote_exchange']['bins'][identity]
    arms = held_arms(tote)
    if not lifted and memory.get('combination_source_pickup_handoff') is not None and (len(arms) == 2) and (tote['position'][2] - initial['position'][2] >= 0.07) and (tote.get('support_id') is None):
      if api.knowledge('robot_profile')['id'] == 'pal_tiago_dual':
        stable_short_pickup(api, memory, identity, initial)
        tote = api.observe()['world_fact']['tote_exchange']['bins'][identity]
      capture_tote_native_proposals(api, memory, 'first_native_loaded_lift')
      lifted = True
      memory['combination_lifted_tote'] = tote
      memory['combination_lifted_world'] = observation['world_fact']['tote_exchange']
      memory['combination_actual_lift_m'] = tote['position'][2] - initial['position'][2]
      memory['combination_contact_close'] = api.close_gripper(arm='left', max_steps=250)
      state = api.get_robot_state()
      memory['combination_carry_before_world'] = api.observe()['world_fact']['tote_exchange']
      before_relation = measured_tote_grips(memory['combination_carry_before_world']['bins'][identity], state)
      memory['combination_grip_relation_before'] = before_relation
      goals = {}
      delta = -0.02 * np.asarray(state['world_from_robot_base'])[:3, 0] if state['embodiment'] == 'pal_tiago_dual' else np.asarray([0.0, 0.0, 0.02])
      memory['combination_carry_displacement_world_xyz'] = delta.tolist()
      for arm in ['left', 'right']:
        pose = state['arms'][arm]['end_effector_pose']
        pose['position'] = (np.asarray(pose['position']) + delta).tolist()
        goals[arm] = pose
      planned = api.plan_synchronized_motion(goals, strategy={'trajectory_planner': 'curobo'})
      memory['actual_held_plan'] = plan_summary(planned)
      memory['combination_carried_geometry'] = memory['actual_held_plan'].get('attachments', [])
      memory['combination_contained_geometry_ids'] = [row['object_id'] for row in memory['combination_carried_geometry'] if row.get('contained_by') == identity]
      memory['combination_geometry_evidence'] = carried_geometry_evidence(memory['actual_held_plan'], identity, expected_products)
      if planned['ok']:
        memory['actual_held_execution'] = api.execute_trajectory(planned['trajectory'])
      memory['combination_carry_after_world'] = api.observe()['world_fact']['tote_exchange']
      memory['combination_after_held_plan'] = memory['combination_carry_after_world']['bins'][identity]
      after_relation = measured_tote_grips(memory['combination_after_held_plan'], api.get_robot_state())
      memory['combination_grip_relation_after'] = after_relation
      memory['combination_grip_relation_errors'] = grip_relation_errors(before_relation, after_relation)
      memory['combination_grip_relation_valid'] = bool(memory['combination_geometry_evidence']['shared_tote_geometry'] and planned.get('ok') is True and (memory.get('actual_held_execution', {}).get('ok') is True) and all((row['translation_m'] <= 0.02 and row['rotation_rad'] <= 0.15 for row in memory['combination_grip_relation_errors'].values())))
      memory['combination_path_constraints'] = {'planned_path_check': 'frozen logistics_planning_service._carry_constraint checks every exported sample; rejects >.01m or >.1rad relative dual-TCP change', 'executed_follow_check': 'frozen logistics_motion.validate_attachment_follow checks each real waypoint for tote and contained goods; rejects >.02m or >.15rad drift', 'planner': planned.get('trajectory', {}).get('planner'), 'provider': planned.get('trajectory', {}).get('planning_provider'), 'all_native_waypoints_returned_ok': memory.get('actual_held_execution', {}).get('ok') is True, 'measured_boundary_relations_retained': True}
    if lifted and memory.get('actual_held_execution', {}).get('ok') is True:
      handoff = memory['combination_source_pickup_handoff']
      loaded_return_begin(api, memory, handoff)
      support = loaded_return_until_support(api, memory)
      if support.get('needs_original_source_release') is not True:
        raise ValueError('original source release requires actual first correct-support boundary')
      for release_index in range(12000):
        fresh = api.observe()
        release_command = api.controller_step(fresh, public_task, protocol='loaded_tote_tools_v1')
        release_status = api.controller_status()
        release_states = memory.setdefault('combination_source_release_states', [])
        if not release_states or release_states[-1] != release_status:
          release_states.append(release_status)
        if release_status.get('status') == 'failed':
          raise ValueError('native original-source release failed: ' + str(release_status))
        if release_status.get('status') == 'source_release_complete':
          if release_status.get('source_release', {}).get('native_final_evidence', {}).get('complete') is not True:
            raise ValueError('fresh native complete cargo/placement evidence missing')
          break
        if release_command is None:
          raise ValueError('source release stopped before completion')
        api.command(release_command)
      else:
        raise ValueError('bounded original source release did not complete')
      stable = verify_loaded_return_release(api, memory)
      final_status = api.controller_status()
      final_evidence = final_status.get('source_release', {}).get('native_final_evidence', {})
      if final_status.get('status') != 'source_release_complete' or final_evidence.get('complete') is not True:
        raise ValueError('fresh final native placement/containment refused after stability windows')
      samples = memory['loaded_guarded_return']['release_samples']
      before, final = (samples[0]['tote'], samples[1]['tote'])
      memory['combination_placed_world'] = final_evidence['placed_world']
      memory['combination_placed_tote_before'] = before
      memory['combination_placed_tote_final'] = final
      memory['combination_place_motion_m'] = float(np.linalg.norm(np.asarray(final['position']) - before['position']))
      orientation_dot = abs(sum((a * b for a, b in zip(before['quaternion_xyzw'], final['quaternion_xyzw']))))
      memory['combination_place_rotation_rad'] = 2 * math.acos(min(1.0, orientation_dot))
      placed = stable.get('stable_placement') is True and final_evidence['complete'] is True
      memory['combination_stable_placement'] = placed
      memory['combination_return_original_support_id'] = handoff['original_support_id']
      memory['combination_final_native_return_evidence'] = final_evidence
      memory['combination_completed_exchange_claimed'] = False
      capture_tote_native_proposals(api, memory, 'native_stable_original_support_return')
      break
    command = api.controller_step(observation, public_task, protocol='loaded_tote_tools_v1')
    status = api.controller_status()
    if restore_for_pending_pick(api, memory, status):
      continue
    if status.get('handoff') is not None and memory.get('combination_source_pickup_handoff') is None:
      memory['combination_source_pickup_handoff'] = status['handoff']
      continue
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
  if memory['actual_held_plan'].get('ok') is not True or memory.get('actual_held_execution', {}).get('ok') is not True:
    raise ValueError('actual carried geometry path has not passed; source placement evidence preserved')
  if not memory.get('combination_geometry_evidence', {}).get('complete'):
    raise ValueError('native contained cargo geometry incomplete: ' + str(memory.get('combination_geometry_evidence')))
  if not memory.get('combination_grip_relation_valid'):
    raise ValueError('actual bimanual grasp relation failed; measured before/after world evidence preserved')
  api.mark('unscored_tote_tool_combination_closed')

def policy(api, memory, public_task):
  goal = public_task['goal']
  if len(goal.get('targets') or [goal]) != 1:
    raise ValueError('tote_v12 diagnostic consumer requires exactly one exchange target')
  policy_tools(api, memory, public_task)
  native_tote_combination(api, memory, public_task)
