"""FEDE model adapter around pinned ASPIRE/cuRobo V2 planning.

Source: cap_harness/providers/curobo/service.py, ASPIRE
fa00f0ef2bc1d91d594b9aa502c22133c9f538f7, Apache-2.0. Reuses its joint-state,
goal, feasibility, trajectory and cache-purge code. Model/scene inputs are FEDE's.
Run only on trusted loopback: python -m fede.eal.logistics_planning_service.
"""
from __future__ import annotations
import copy
from collections import OrderedDict
import json
import hashlib
import os
from pathlib import Path
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .logistics_planning_models import ROOT, SOURCES, build_model, digest, provider_revision, source_pair_collisions, EXACT_SELF_PAIRS, CARRIED_SPHERES_PER_ARM
from .logistics_providers import upstream
upstream()
from cap_harness.providers.curobo import service as original
from cap_harness.providers.wire import encode_numpy

app = FastAPI(title='FEDE source-model cuRobo adapter')
_PLANNERS, _LOCK = OrderedDict(), threading.Lock()
PLANNER_CACHE_LIMIT = 3
CACHE = ROOT / '.cache/logistics_planning'
REVISION = provider_revision()
from importlib.metadata import version
RUNTIME = {name:version(name) for name in ('torch','cuda-core','cuda-bindings','warp-lang','nvidia-curobo')}


class Request(BaseModel):
    model: str
    profile: dict
    joint_positions: dict[str,list[float]]
    joint_names: dict[str,list[str]]
    measured_joints: dict[str,float]
    targets: dict[str,dict]
    scene: list[dict]
    attachments: list[dict] = []
    scene_hash: str
    dt_s: float
    provider_revision: str
    robot_source_sha256: str
    # These fields preserve upstream's frame/context contract.
    base_frame: str = 'robot_base'
    base_transforms: dict[str,list[list[float]]] = {}
    end_effector_links: dict[str,str] = {}
    voxel_size_m: float = .01
    runtime_contract: dict | None = None


def _model(request):
    if request.model not in {'g1_dex3','pal_tiago_dual'} or request.profile.get('id') != request.model:
        raise ValueError('unrecognized native planning model')
    import hashlib
    if 'sha256:' + hashlib.sha256(SOURCES[request.model].read_bytes()).hexdigest() != request.robot_source_sha256:
        raise ValueError('robot source changed relative to frozen planning context')
    path = build_model(request.model, request.profile, CACHE / 'models')
    import yaml
    cfg = yaml.safe_load(path.read_text())
    kin = cfg['robot_cfg']['kinematics']
    names = kin['cspace']['joint_names']
    active = [n for arm in request.targets for n in request.joint_names[arm]]
    if len(set(active)) != len(active) or set(active)-set(names): raise ValueError('planning joints do not match source model')
    if set(names)-set(request.measured_joints): raise ValueError('incomplete measured joint context')
    kin['lock_joints'] = {n:request.measured_joints[n] for n in names if n not in active}
    kin['tool_frames'] = [arm + '_planning_tcp' for arm in request.targets]
    # Collision pairs within a rigid cluster cannot change separation during
    # this plan. Source joints not being executed are locked to readback, so
    # these are assembly contacts, while every moving arm/body/cross-arm pair
    # remains checked. This also handles locked fingers on the same palm.
    urdf = ET.parse(Path(path).with_name('robot.urdf')).getroot()
    parent = {j.find('child').get('link'):(j.find('parent').get('link'),j.get('name')) for j in urdf.findall('joint')}
    def moving_ancestors(link):
        result=set()
        while link in parent:
            link,joint=parent[link]
            if joint in active: result.add(joint)
        return frozenset(result)
    clusters={link:moving_ancestors(link) for link in kin['collision_link_names']}
    for first in clusters:
        ignored=kin['self_collision_ignore'].setdefault(first,[])
        ignored.extend(second for second in clusters if second!=first and clusters[first]==clusters[second])
    kin['cspace']['default_joint_position'] = [request.measured_joints[n] for n in names]
    for attachment in request.attachments:
        arm = attachment['carrier']
        key = arm + '_carried_geometry'
        spheres = attachment['spheres']
        old = [s for s in kin['collision_spheres'][key] if s['radius'] > 0]
        if len(old) + len(spheres) > CARRIED_SPHERES_PER_ARM: raise ValueError('carried collision geometry exceeds planner capacity')
        values = old + spheres
        kin['collision_spheres'][key] = values + [{'center':[0.,0.,0.], 'radius':-100.}] * (CARRIED_SPHERES_PER_ARM-len(values))
        # Contact exemptions cover only the measured gripping links. The other
        # arm remains an obstacle throughout the same joint planning problem.
        for other in attachment['arms']:
            for link in kin['collision_link_names']:
                if link.startswith(other+'_hand_') or link.startswith('gripper_'+other):
                    kin['self_collision_ignore'].setdefault(key,[]).append(link)
                    kin['self_collision_ignore'].setdefault(link,[]).append(key)
    return cfg, str(path), active


def _update_kinematics(planner, config):
    from curobo._src.types.robot import RobotCfg
    from curobo._src.robot.kinematics.kinematics import Kinematics
    new = RobotCfg.create(config, planner.device_cfg)
    # Optimizer, metrics, IK and graph rollouts may own distinct tensor copies.
    # Update all of them in place to preserve captured CUDA graph addresses.
    seen = set()
    def visit(value, depth=0):
        if id(value) in seen or depth > 12: return
        seen.add(id(value))
        if isinstance(value,Kinematics):
            value.update_kinematics_config(new.kinematics.kinematics_config)
            return
        if isinstance(value,dict): values = value.values()
        elif isinstance(value,(list,tuple)): values = value
        elif type(value).__module__.startswith('curobo') and hasattr(value,'__dict__'): values = vars(value).values()
        else: return
        for item in values: visit(item, depth+1)
    visit(planner)


def _carry_constraint(request, names, values):
    shared = [a for a in request.attachments if len(a['arms']) > 1]
    if not shared:
        return None
    if request.model == 'g1_dex3':
        from .g1_kinematics import G1Kinematics
        model, suffix = G1Kinematics(), '_palm'
    else:
        from .tiago_kinematics import TiagoKinematics
        model, suffix = TiagoKinematics(SOURCES[request.model],request.profile), '_grasp'
    initial = model.frames(request.measured_joints,np.eye(4))
    from scipy.spatial.transform import Rotation
    for index,row in enumerate(values):
        frames = model.frames({**request.measured_joints,**dict(zip(names,row))},np.eye(4))
        for attachment in shared:
            carrier = attachment['carrier']+suffix
            for arm in attachment['arms']:
                other = arm+suffix
                expected = np.linalg.inv(initial[carrier]) @ initial[other]
                actual = np.linalg.inv(frames[carrier]) @ frames[other]
                position = float(np.linalg.norm(actual[:3,3]-expected[:3,3]))
                angle = float(Rotation.from_matrix(actual[:3,:3] @ expected[:3,:3].T).magnitude())
                if position > .01 or angle > .1:
                    return {'sample':index,'object_id':attachment['object_id'],
                            'position_error_m':position,'orientation_error_rad':angle}
    return None


def plan(request):
    began = time.monotonic()
    if request.provider_revision != REVISION: raise ValueError('planner service revision differs from frozen client')
    if request.runtime_contract is not None:
        expected = {key:health()[key] for key in ('provider_revision','runtime','upstream_commit','collision_enabled')}
        if request.runtime_contract != {**expected,'contract_hash':digest(expected)}:
            raise ValueError('planning runtime differs from the frozen round provider contract')
    if os.environ.get('CAP_HARNESS_CUROBO_DISABLE_COLLISION','0') != '0':
        raise ValueError('FEDE planning refuses collision-disabled runtime')
    if (not np.isfinite(request.dt_s) or not 0 < request.dt_s <= 1 or not request.scene
            or set(request.targets) != set(request.joint_positions) or set(request.targets) != set(request.joint_names)):
        raise ValueError('invalid planning scene, timing or arm context')
    if digest({'scene':request.scene,'attachments':request.attachments}) != request.scene_hash:
        raise ValueError('planning scene binding mismatch')
    model_started = time.monotonic()
    config, path, active = _model(request)
    model_s = time.monotonic()-model_started
    contact_layout = [(a['carrier'],a['arms']) for a in request.attachments]
    key = (path, tuple(request.targets), request.dt_s, json.dumps(contact_layout,sort_keys=True))
    planner = _PLANNERS.get(key)
    if planner is not None:
        _PLANNERS.move_to_end(key)
    cold = planner is None
    from curobo.scene import Scene, Cuboid, Mesh
    # Preserve exact surfaces while using one BVH, as upstream does for its
    # observed scene. A large mostly empty obstacle cache multiplies graph
    # batches by every cache slot and can overflow Warp's 32-bit launch extent.
    vertices, faces, offset = [], [], 0
    for item in request.scene:
        if 'dims' in item:
            mesh = Cuboid(**item).get_trimesh_mesh(transform_with_pose=True)
            points, triangles = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        else:
            points, triangles = np.asarray(item['vertices'],dtype=float), np.asarray(item['faces'],dtype=int)
        if (points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all()
                or triangles.ndim!=2 or triangles.shape[1]!=3 or triangles.min()<0 or triangles.max()>=len(points)):
            raise ValueError('malformed native collision surface')
        vertices.extend(points.tolist()); faces.extend((triangles+offset).tolist()); offset += len(points)
    scene = Scene(mesh=[Mesh(name='fede_native_scene',pose=[0,0,0,1,0,0,0],vertices=vertices,faces=faces)])
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
    build_started = time.monotonic()
    if cold:
        if len(_PLANNERS) >= PLANNER_CACHE_LIMIT:
            import gc
            import torch
            _,old = _PLANNERS.popitem(last=False)
            del old
            gc.collect()
            torch.cuda.empty_cache()
        cfg = MotionPlannerCfg.create(robot=config, scene_model=scene, self_collision_check=True,
                                      collision_cache={'mesh':1})
        cfg.trajopt_solver_config.interpolation_dt = request.dt_s
        cfg.trajopt_solver_config.maximum_trajectory_dt = max(request.dt_s,.1)
        from .logistics_planning_costs import configure_partial_world_cost
        planner = MotionPlanner(cfg)
        scope = configure_partial_world_cost(planner,Path(path).with_name('robot.urdf'),active)
        planner.fede_collision_scope = scope
        planner.warmup(enable_graph=True,num_warmup_iterations=2)
        _PLANNERS[key] = planner
    else:
        _update_kinematics(planner,config)
        original._purge_scene_mesh_cache(planner)
        planner.update_world(scene)
    build_s = time.monotonic()-build_started
    current = original._state(request,planner)
    current.position.copy_(current.position.new_tensor([[request.measured_joints[n] for n in planner.joint_names]]))
    target_values = dict(request.measured_joints)
    pose_targets = {}
    from curobo.types import JointState
    import torch
    # Mixed joint/pose targets use source bounded IK in the caller. All targets
    # here form one full active-joint goal; no independent arm path is composed.
    if all(target['type']=='pose' for target in request.targets.values()):
        pose_targets = {arm:original.Target(**target) for arm,target in request.targets.items()}
        feasibility = original._configuration_feasibility(planner,current,current)
        goal = None
    elif all(target['type']=='joints' for target in request.targets.values()):
        for arm,target in request.targets.items():
            values = np.asarray(target['joint_positions'],dtype=float)
            if values.shape != (len(request.joint_names[arm]),) or not np.isfinite(values).all(): raise ValueError('invalid target joints')
            target_values.update(zip(request.joint_names[arm],values))
        goal = JointState.from_position(torch.tensor([[target_values[n] for n in planner.joint_names]],device='cuda',dtype=torch.float32),joint_names=list(planner.joint_names))
        feasibility = original._configuration_feasibility(planner,current,goal)
    else:
        raise ValueError('mixed goals must be composed with source IK by the client')
    if feasibility is not None and not all(feasibility):
        return {'ok':False,'error':{'type':'start_collision' if not feasibility[0] else 'goal_collision',
                'message':'source model configuration is infeasible'},'feasibility':list(feasibility),
                'constraints_start':original._configuration_constraint_detail(planner,current),
                'constraints_goal':original._configuration_constraint_detail(planner,goal if goal is not None else current)}
    for label, values_to_check in [('start_collision',request.measured_joints), ('goal_collision',target_values)]:
        witnesses = source_pair_collisions(request.model,[values_to_check])
        if witnesses:
            return {'ok':False,'error':{'type':label,'message':'source wrist meshes intersect'},'collision_witnesses':witnesses}
    result = (planner.plan_pose(original._goal(request,pose_targets,planner,current),current)
              if pose_targets else planner.plan_cspace(goal,current))
    values, source_dt, names = original._trajectory(result,planner=planner,current=current,goal_state=goal)
    # Validate the complete interpolated path with the same world/self model.
    # cuRobo reconstructs locked coordinates in its exported trajectory. The
    # graph validator operates only on active DoFs, in its own declared order.
    active_values = values[:,[names.index(n) for n in planner.joint_names]]
    for index,name in enumerate(names):
        if name not in planner.joint_names and not np.allclose(values[:,index],request.measured_joints[name],atol=1e-5,rtol=0):
            raise ValueError('exported path changed a locked native coordinate: '+name)
    feasible = planner.graph_planner.check_samples_feasibility(torch.tensor(active_values,device='cuda',dtype=torch.float32))
    if feasible is None or not bool(feasible.all()): raise ValueError('planner returned an unverified intermediate configuration')
    witnesses = source_pair_collisions(request.model,[{**request.measured_joints,**dict(zip(names,row))} for row in values])
    if witnesses:
        return {'ok':False,'error':{'type':'no_solution','message':'planned path intersects source wrist meshes'},'collision_witnesses':witnesses}
    carry = _carry_constraint(request,names,values)
    if carry is not None:
        return {'ok':False,'error':{'type':'holding_constraint','message':'planned path changes the measured bimanual grasp relation'},'witness':carry}
    return {'ok':True,'joint_positions_base64':{arm:encode_numpy(values[:,[names.index(n) for n in request.joint_names[arm]]]) for arm in request.targets},
            'dt_s':source_dt,'collision_aware':True,'planner':'fede_source_curobo_v2',
            'scene_hash':request.scene_hash, 'provider_revision':REVISION,
            'timing':{'cold_build':cold,'model_load_or_export_s':model_s,
                      'build_or_update_s':build_s,'total_s':time.monotonic()-began,
                      'network_only_s':None},
            'model_ref':path, 'collision_scope':{**planner.fede_collision_scope,
                'robot_geometry':'source fitted spheres; fitting coverage recorded in model provenance, not an exact full-mesh certificate',
                'exact_source_mesh_self_collision_pairs':EXACT_SELF_PAIRS.get(request.model,[])},
            'model_config_sha256':'sha256:'+hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'active_joint_names':list(planner.joint_names)}


@app.get('/health')
def health():
    return {'ok':True,'models':['g1_dex3','pal_tiago_dual'],'cached_planners':len(_PLANNERS),
            'planner_cache_limit':PLANNER_CACHE_LIMIT,
            'upstream_commit':'fa00f0ef2bc1d91d594b9aa502c22133c9f538f7','collision_enabled':True,
            'provider_revision':REVISION,'runtime':RUNTIME}


@app.post('/fede/plan')
def endpoint(request: Request):
    with _LOCK:
        try: return plan(request)
        except HTTPException as exc:
            return {'ok':False,'error':{'type':'no_solution' if exc.status_code == 422 else 'service_fault','message':str(exc.detail)}}
        except (ValueError,KeyError,TypeError) as exc:
            return {'ok':False,'error':{'type':'invalid_planning_context','message':str(exc)}}
        except OSError as exc:
            if exc.errno == 122: raise
            return {'ok':False,'error':{'type':'service_fault','message':str(exc)}}
        except Exception as exc:
            import logging
            logging.exception('native planning service failed')
            return {'ok':False,'error':{'type':'service_fault','message':str(exc)}}


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8118,workers=1)
