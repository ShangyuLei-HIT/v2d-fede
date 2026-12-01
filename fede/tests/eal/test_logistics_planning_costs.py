"""World/self geometry separation contracts; no simulator or physical claim."""
from types import SimpleNamespace
import pytest


def test_stationary_support_world_mask_does_not_change_full_self_geometry(monkeypatch):
    pytest.importorskip('curobo')
    import torch
    from curobo._src.cost.cost_scene_collision import SceneCollisionCost
    from fede.eal.logistics_planning_costs import NativeSceneCollisionCost
    received=[]
    def forward(self,state,*args):
        received.append(state.robot_spheres.clone())
        return state.robot_spheres[...,3].sum()
    monkeypatch.setattr(SceneCollisionCost,'forward',forward)
    cost=NativeSceneCollisionCost.__new__(NativeSceneCollisionCost)
    cost.config=SimpleNamespace(fede_environment_mask=torch.tensor([False,True]))
    original=torch.tensor([[[[0.,0.,0.,.2],[1.,0.,1.,.1]]]])
    state=SimpleNamespace(robot_spheres=original.clone())
    cost.forward(state)
    assert received[0][0,0,0,3]==-100.
    assert received[0][0,0,1,3]==original[0,0,1,3]
    assert torch.equal(state.robot_spheres,original)
