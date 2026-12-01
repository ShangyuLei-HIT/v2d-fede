"""Unscored TIAGO Sorting setter supplement; no object/task manipulation.

Only direct shared set_gripper/set_grippers motor calls plus native readbacks.
The original work order/predicate stays untouched; this is not a full combination.
"""

def require_ok(value, label):
    if not isinstance(value, dict) or value.get('ok') is not True:
        raise ValueError(label + ': actual native tool refused: ' + str(value))
    return value


def gripper_state(api):
    state = api.get_robot_state()
    if state.get('embodiment') != 'pal_tiago_dual':
        raise ValueError('setter supplement requires the actual TIAGO embodiment')
    for side in ['left', 'right']:
        arm = state['arms'][side]
        value, joints = arm.get('gripper_position'), arm.get('gripper_joint_positions')
        if (type(value) not in (int, float) or not math.isfinite(value)
                or value < 0. or value > 1. or not isinstance(joints, list) or not joints
                or any(type(q) not in (int, float) or not math.isfinite(q) for q in joints)):
            raise ValueError('missing measured normalized gripper/encoder state: ' + side)
    return state


def target_away_from(value):
    return .25 if value > .5 else .75


def raw_displacement(before, after, side):
    a, b = before['arms'][side]['gripper_joint_positions'], after['arms'][side]['gripper_joint_positions']
    if len(a) != len(b):
        raise ValueError('native gripper encoder order changed')
    return max(abs(x-y) for x,y in zip(a,b))


def batch_and_measure(api, targets):
    first = None
    for attempt in range(1200):
        result = require_ok(api.set_grippers(targets), 'direct bilateral setter')
        if first is None:
            first = result
        measured = gripper_state(api)
        errors = {side: abs(measured['arms'][side]['gripper_position']-targets[side]) for side in ['left','right']}
        if max(errors.values()) <= .05:
            return {'first_return':first, 'last_return':result, 'dispatches':attempt+1,
                    'measured_state':measured, 'normalized_errors':errors}
    raise ValueError('bilateral native setter failed its original normalized tolerance within bounded calls')


def policy(api, memory, public_task):
    memory['evidence_role'] = 'supplemental_shared_setters_only'
    memory['task_success_claimed'] = False
    memory['full_functional_combination_claimed'] = False
    memory['original_work_order_modified'] = False
    memory['public_task'] = public_task
    memory['task_context'] = api.get_task_context()
    if (not isinstance(memory['task_context'], dict)
            or not str(memory['task_context'].get('task_id', '')).startswith('physical_sorting')):
        raise ValueError('setter supplement requires the original Sorting task context')
    memory['readback_provenance'] = 'native articulation joint encoders; source calibrated normalized stroke'
    memory['normalized_tolerance'] = .05
    initial = gripper_state(api)
    memory['initial_state'] = initial
    single_target = target_away_from(initial['arms']['right']['gripper_position'])
    memory['single_target'] = single_target
    memory['set_gripper'] = require_ok(api.set_gripper(single_target, arm='right', max_steps=300), 'direct right setter')
    after_single = gripper_state(api)
    memory['after_single_state'] = after_single
    memory['single_normalized_error'] = abs(after_single['arms']['right']['gripper_position']-single_target)
    memory['single_raw_displacement'] = raw_displacement(initial, after_single, 'right')
    if (memory['single_normalized_error'] > .05 or memory['single_raw_displacement'] <= .0001
            or after_single['timestamp_s'] <= initial['timestamp_s']):
        raise ValueError('direct single setter lacks real nonzero measured native motion')
    targets = {side:target_away_from(after_single['arms'][side]['gripper_position']) for side in ['left','right']}
    memory['bilateral_targets'] = targets
    batch = batch_and_measure(api, targets)
    memory['set_grippers'] = batch
    after_batch = batch['measured_state']
    memory['batch_raw_displacements'] = {side:raw_displacement(after_single,after_batch,side) for side in ['left','right']}
    if (any(value <= .0001 for value in memory['batch_raw_displacements'].values())
            or after_batch['timestamp_s'] <= after_single['timestamp_s']):
        raise ValueError('bilateral setter lacks measured nonzero motion in both native grippers')
    memory['final_open'] = batch_and_measure(api, {'left':1., 'right':1.})
    memory['supplement_complete'] = True
