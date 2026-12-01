"""Thin full-information client for FEDE's source-model ASPIRE/cuRobo adapter."""
from __future__ import annotations
import copy
import numpy as np
from scipy.spatial.transform import Rotation

from .logistics_skills import failure, finite_array
from .timing import timing_measure


def freeze_provider_contract():
    """Read a live provider identity once before freezing a whole round."""
    import requests
    from .logistics_planning_models import provider_revision, digest
    with requests.Session() as session:
        session.trust_env = False
        response = session.get('http://127.0.0.1:8118/health',timeout=(2.,10.))
        response.raise_for_status()
        health = response.json()
    if (health.get('ok') is not True or health.get('collision_enabled') is not True
            or health.get('provider_revision') != provider_revision()):
        raise ValueError('live planning provider differs from the round implementation')
    contract = {key:health[key] for key in ('provider_revision','runtime','upstream_commit','collision_enabled')}
    return {**contract,'contract_hash':digest(contract)}


def _failed_planning_context(skills, context):
    """Keep failed-plan diagnostics small with lossless, readable geometry.

    A failed search does not need an executable trajectory context. Repeating
    its complete collision meshes for every rejected candidate can make a
    generated repair message gigabytes long. Retain each exact scene once in
    this native root and expose it through the existing detached knowledge API.
    Actual planner inputs and successful trajectory contexts remain unchanged.
    """
    import hashlib
    import re
    from pathlib import Path
    from .logistics_planning_models import digest
    from .scenes.generator import write_new_json

    scene_hash = context['scene_hash']
    if not isinstance(scene_hash, str) or not re.fullmatch(r'sha256:[0-9a-f]{64}', scene_hash):
        raise ValueError('failed planning context requires an exact scene SHA256')
    key = 'planning_scene_by_hash'
    scenes = skills.owner._knowledge.setdefault(key, {})
    if scene_hash not in scenes:
        geometry = {'scene': context['scene'], 'attachments': context['attachments']}
        if digest(geometry) != scene_hash:
            raise ValueError('failed planning geometry differs from its scene hash')
        document = {'schema': 'fede.eal.failed_planning_geometry.v1',
            'scene_hash': scene_hash, 'information_channel': 'world_fact',
            'source': context.get('source'), **geometry}
        path = Path(skills.owner._output).resolve() / 'planning_contexts' / (scene_hash[7:] + '.json')
        # Immutable publication propagates quota and I/O failures; there is no
        # alternate storage location or missing-geometry success path.
        write_new_json(path, document)
        with path.open('rb') as stream:
            artifact_hash = 'sha256:' + hashlib.file_digest(stream, 'sha256').hexdigest()
        scenes[scene_hash] = {**document, 'artifact_ref': str(path),
                             'artifact_sha256': artifact_hash}
    saved = scenes[scene_hash]
    result = {name: copy.deepcopy(value) for name, value in context.items() if name != 'scene'}
    result['scene_ref'] = {'scene_hash': scene_hash,
        'artifact_ref': saved['artifact_ref'], 'artifact_sha256': saved['artifact_sha256'],
        'knowledge_key': key, 'knowledge_selector': scene_hash,
        'read': 'api.knowledge(knowledge_key)[knowledge_selector]',
        'information_channel': 'world_fact', 'geometry_retained_in_full': True}
    return result


def plan(skills, targets, options):
    import hashlib
    import requests
    from .logistics_planning_models import SOURCES, provider_revision
    from .logistics_providers import upstream
    upstream()
    from cap_harness.providers.http import HttpProviderClient, ProviderHttpError
    from cap_harness.providers.wire import decode_numpy
    from .logistics_planning_scene import capture
    from .scenes.embodiments import native_profile
    try:
        with timing_measure('planning.capture_scene',category='planning'):
            context = capture(skills)
    except (ValueError,KeyError,ImportError) as exc:
        return failure('planning_scene_unavailable',str(exc))
    names = {arm:skills._names(arm) for arm in targets}
    measured = context['joint_positions']
    profile = skills.owner._knowledge['robot_profile']
    if 'joint_groups' not in profile: profile = native_profile(profile['id'])
    quantum = skills.owner._knowledge['action_contract']['duration']['quantum_seconds']
    dt = float(options.get('dt_s',quantum*max(1,round(.04/quantum))))
    if not np.isfinite(dt) or not 0 < dt <= 1 or abs(dt/quantum-round(dt/quantum)) > 1e-6:
        raise ValueError('planning dt must align with the native clock')
    goals = {}
    pose_count = sum(isinstance(goal,dict) and 'position' in goal for goal in targets.values())
    for arm,goal in targets.items():
        if isinstance(goal,dict) and 'position' in goal:
            if options.get('pose_planner','integrated') == 'integrated' and pose_count == len(targets):
                desired = skills._pose(goal)
                inverse = np.linalg.inv(np.asarray(context['base']))
                rotation = inverse[:3,:3] @ desired['rotation']
                goals[arm] = {'type':'pose', 'position':(inverse[:3,:3]@desired['position']+inverse[:3,3]).tolist(),
                              'quaternion_wxyz':np.roll(Rotation.from_matrix(rotation).as_quat(),1).tolist(),'frame':'robot_base'}
                continue
            solved = skills.owner.solve_ik(goal,arm=arm,backend=options.get('ik_solver'))
            if not solved.get('quality',{}).get('converged'): return failure('ik_failed','source IK did not converge',quality=solved.get('quality'))
            goal = solved['joint_positions']
        goals[arm] = {'type':'joints','joint_positions':skills._validate_joints(arm,finite_array(goal,(len(names[arm]),))).tolist()}
    payload = {'model':profile['id'],'profile':profile,'measured_joints':measured,
               'joint_names':names,'joint_positions':{arm:[measured[n] for n in names[arm]] for arm in targets},
               'targets':goals,'scene':context['scene'],'attachments':context['attachments'],
               'scene_hash':context['scene_hash'],'dt_s':dt, 'provider_revision':provider_revision(),
               'robot_source_sha256':'sha256:' + hashlib.sha256(SOURCES[profile['id']].read_bytes()).hexdigest()}
    payload['end_effector_links'] = {arm:arm+'_planning_tcp' for arm in targets}
    payload['base_transforms'] = {arm:np.eye(4).tolist() for arm in targets}
    contract = skills.owner._knowledge.get('initial_contract',{}).get('planning_provider_contract')
    if contract is not None:
        payload['runtime_contract'] = contract
    try:
        with timing_measure('planning.provider_roundtrip',category='planning'):
            with requests.Session() as session:
                session.trust_env = False
                response = HttpProviderClient('http://127.0.0.1:8118',timeout_s=(2.,240.),max_retries=0,session=session).post_json('/fede/plan',payload)
    except ProviderHttpError as exc:
        return failure('planner_service_fault',exc.error.message)
    if response.get('ok') is not True:
        return {**response,'diagnostics':{'planning_context':_failed_planning_context(skills, context),
            'provider_revision':payload['provider_revision'],'robot_source_sha256':payload['robot_source_sha256']}}
    if (response.get('collision_aware') is not True or response.get('scene_hash') != context['scene_hash']
            or response.get('provider_revision') != payload['provider_revision']):
        return failure('invalid_plan','planning response lacks matching collision context')
    try:
        raw = {arm:decode_numpy(response['joint_positions_base64'][arm]) for arm in targets}
        for arm,values in raw.items():
            if values.ndim != 2 or not len(values):
                raise ValueError('empty or malformed arm path')
            skills._validate_joints(arm,finite_array(values,(len(values),len(names[arm]))))
        source_dt = float(response['dt_s'])
    except (KeyError,TypeError,ValueError,OverflowError) as exc:
        return failure('invalid_plan',str(exc))
    counts = {len(v) for v in raw.values()}
    if len(counts) != 1 or min(counts) < 1: return failure('invalid_plan','unequal or empty arm paths')
    if not np.isfinite(source_dt) or source_dt <= 0: return failure('invalid_plan','invalid planner timing')
    # Preserve upstream timing by repeating samples rather than smoothing a
    # collision-checked path onto a different grid. Each original segment is
    # traversed with bounded joint increments and a native integer period.
    duration = max(dt,source_dt)
    period = quantum * np.ceil(duration/quantum)
    maximum = skills.owner._knowledge['action_contract']['duration']['maximum_seconds']
    repeat = max(1,int(np.ceil(period/maximum)))
    period = quantum * np.ceil(period/repeat/quantum)
    paths = {}
    for arm,values in raw.items():
        skills._validate_joints(arm,finite_array(values,(next(iter(counts)),len(names[arm]))))
        paths[arm] = np.repeat(values,repeat,axis=0).tolist()
    if len(next(iter(paths.values()))) > 5000: return failure('planning_budget','planner path exceeds waypoint cap')
    trajectory = {'joint_positions':paths,'expected_start':payload['joint_positions'],'dt_s':float(period),
                  'embodiment':profile['id'],'joint_names':names,'collision_aware':True,
                  'planner':'fede_source_curobo_v2','planning_context':context,'planning_diagnostics':response.get('timing'),
                  'planning_provider':{key:response.get(key) for key in ('provider_revision','model_ref','model_config_sha256','collision_scope')}}
    if len(targets) == 1:
        arm = next(iter(targets))
        for field in ('joint_positions','expected_start','joint_names'): trajectory[field] = trajectory[field][arm]
        trajectory['arm'] = arm
    return {'ok':True,'trajectory':trajectory,'collision_aware':True}


def validate_context(skills, trajectory):
    from .logistics_planning_scene import capture
    original = trajectory.get('planning_context')
    if not isinstance(original,dict): return failure('invalid_plan','collision-aware path lacks source context')
    current = capture(skills)
    if current['scene_hash'] != original['scene_hash']:
        return failure('stale_scene','native collision or grasp geometry changed after planning')
    if not np.allclose(current['base'],original['base'],atol=.003,rtol=0):
        return failure('stale_context','native base changed after planning')
    planned = set(trajectory['joint_names'] if isinstance(trajectory['joint_names'],list)
                  else [n for names in trajectory['joint_names'].values() for n in names])
    for name,value in original['joint_positions'].items():
        if name not in planned and abs(current['joint_positions'][name]-value) > .01:
            return failure('stale_context','a non-planning native joint changed',joint=name)
    return {'ok':True}


def validate_attachment_follow(skills, trajectory):
    attachments = trajectory.get('planning_context',{}).get('attachments',[])
    if not attachments: return {'ok':True}
    objects = skills.native.evaluation_state().get('objects',{})
    for attachment in attachments:
        identity=attachment['object_id']; state=objects.get(identity)
        if state is None: return failure('attachment_unobservable','held object lost native readback',object_id=identity)
        q=state.get('quaternion_wxyz')
        if q is None:
            q=state['quaternion_xyzw']; q=[q[3],*q[:3]]
        actual=np.eye(4); actual[:3,3]=state['position']; actual[:3,:3]=Rotation.from_quat(np.roll(q,-1)).as_matrix()
        expected=skills._end_pose(attachment['carrier']) @ np.asarray(attachment['carrier_from_object'])
        position=float(np.linalg.norm(actual[:3,3]-expected[:3,3]))
        angle=float(Rotation.from_matrix(actual[:3,:3] @ expected[:3,:3].T).magnitude())
        if position>.02 or angle>.15:
            return failure('attachment_lost','actual object did not follow the planned rigid carry',
                           object_id=identity,position_error_m=position,orientation_error_rad=angle,grasp_verified=False)
    return {'ok':True,'grasp_verified':False}
