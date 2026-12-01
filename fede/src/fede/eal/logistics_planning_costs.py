"""Partial-robot world cost adapter over cuRobo's unchanged collision kernels.

Non-planning joints are locked to current readback. Their geometry remains in
full robot self-collision checks, including the other arm, while world sweeps
check geometry that can move under this plan. This retains measured stationary
foot/wheel support contacts without erasing the floor or other world obstacles.
Native contact/stability guards still govern the actual balanced robot.
"""
from __future__ import annotations
import copy
import xml.etree.ElementTree as ET
import torch
from curobo._src.cost.cost_scene_collision import SceneCollisionCost


class NativeSceneCollisionCost(SceneCollisionCost):
    def forward(self, state, idxs_env_query=None, trajectory_dt=None):
        mask = self.config.fede_environment_mask
        spheres = state.robot_spheres
        selected = copy.copy(state)
        radii = torch.where(mask, spheres[..., 3], -100.)
        selected.robot_spheres = torch.cat((spheres[..., :3], radii.unsqueeze(-1)), dim=-1)
        return super().forward(selected, idxs_env_query, trajectory_dt)


def configure_partial_world_cost(config, urdf_path, active):
    from curobo._src.robot.kinematics.kinematics_cfg import KinematicsCfg
    from curobo._src.cost.cost_scene_collision_cfg import SceneCollisionCostCfg
    tree = ET.parse(urdf_path).getroot()
    parents = {j.find('child').get('link'):(j.find('parent').get('link'),j.get('name')) for j in tree.findall('joint')}
    def movable(link):
        while link in parents:
            link,joint = parents[link]
            if joint in active: return True
        return False
    seen, kinematics, costs, instances = set(), [], [], []
    def visit(value, depth=0):
        if id(value) in seen or depth>12: return
        seen.add(id(value))
        if isinstance(value,KinematicsCfg): kinematics.append(value)
        if isinstance(value,SceneCollisionCostCfg): costs.append(value)
        if isinstance(value,SceneCollisionCost): instances.append(value)
        if isinstance(value,dict): values=value.values()
        elif isinstance(value,(list,tuple)): values=value
        elif type(value).__module__.startswith('curobo') and hasattr(value,'__dict__'): values=vars(value).values()
        else: return
        for item in values: visit(item,depth+1)
    visit(config)
    if not kinematics or not costs: raise ValueError('planner has no configured robot/world collision terms')
    params=kinematics[0].kinematics_config
    moving={index for name,index in params.link_name_to_idx_map.items() if movable(name)}
    mask=torch.tensor([int(index) in moving for index in params.link_sphere_idx_map.detach().cpu()],
                      dtype=torch.bool,device=params.link_spheres.device)
    if not bool(mask.any()): raise ValueError('no moving collision geometry in the requested plan')
    for cost in costs:
        cost.class_type=NativeSceneCollisionCost
        cost.fede_environment_mask=mask
    # This pinned cuRobo CostManagerRobot constructs SceneCollisionCost
    # directly instead of honoring SceneCollisionCostCfg.class_type. Adapt the
    # actual instances before warmup/CUDA capture, preserving their buffers and
    # the unchanged full geometry used by the separate self-collision cost.
    if not instances:
        raise ValueError('no constructed world collision costs were adapted')
    for cost in instances:
        cost.__class__=NativeSceneCollisionCost
        cost.config.fede_environment_mask=mask
    return {'world_checked_moving_spheres':int(mask.sum().item()),'full_robot_spheres':len(mask),
            'adapted_world_cost_instances':len(instances),
            'stationary_world_contacts':'preserved native support; full self geometry retained'}
