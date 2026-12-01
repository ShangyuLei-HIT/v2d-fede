"""Synthetic CPU boundary protocol; these fixtures are not physical evidence."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.backends.isaac_tote import IsaacToteBackend
from fede.eal.elevation_station import NativePoseVelocity
from tools.g1_floor_native_initial_gate import install


def fixture(tmp_path, monkeypatch, *, wrong_q=False, wrong_B=False, contact_tick=None):
    scene, output = tmp_path/'scene', tmp_path/'output'
    scene.mkdir();output.mkdir()
    (scene/'manifest.json').write_text(json.dumps({'robot':{'initial_joint_positions':{'q':.2}}}))
    (scene/'map_geometry.json').write_text(json.dumps({'ground_collision':[{'prim_path':'/World/Floor'}]}))
    original=IsaacToteBackend._settle_native_world
    # pytest restores the exact original method after the task-local installer.
    monkeypatch.setattr(IsaacToteBackend,'_settle_native_world',original)
    B=np.eye(4);B[2,3]=.78
    install(scene,output,B)
    b=IsaacToteBackend.__new__(IsaacToteBackend)
    b.profile={'id':'g1_dex3','native_robot_manifest':{'collision_prims':{
        'left_ankle_roll_link':['/World/Robot/left_ankle_roll_link/sole'],
        'right_ankle_roll_link':['/World/Robot/right_ankle_roll_link/sole']}}}
    b.elevation_stations={};b.dt=.001;b.settle_steps=10000;b.render=False
    b.elevation_base_encoder=NativePoseVelocity();b.position_targets={'q':.2}
    b.applied=0;b._apply_targets=lambda:setattr(b,'applied',b.applied+1)
    b._balance_step=lambda:None;b.world=SimpleNamespace(current_time_step_index=2)
    b.base=SimpleNamespace(get_world_pose=lambda:(np.array([.01 if wrong_B else 0.,0.,.78]),np.array([1.,0.,0.,0.])))
    view=SimpleNamespace(body_names=['pelvis'],_physics_view=SimpleNamespace(
        get_link_transforms=lambda:np.array([[0.,0.,.78,0.,0.,0.,1.]])))
    b.robot=SimpleNamespace(dof_names=['q'],get_joint_positions=lambda:np.array([.3 if wrong_q else .2]),
                            _articulation_view=view)
    from fede.eal.scenes.catalog import sorting_runtime_contract
    b.balance_limits=sorting_runtime_contract()['runtime_settings']['effective']['physics']
    b.contacts={('/World/Robot/'+s+'_ankle_roll_link/sole','/World/Floor') for s in ['left','right']}
    b.steps=0
    def step(*,render):
        assert render is False
        b.steps+=1;b.world.current_time_step_index+=1
        if b.steps==contact_tick:b.contacts.add(('/World/Robot/left_wrist/shape','/World/Crate/part01'))
    b.world.step=step
    return b,output,step


def test_actual_existing_10k_steps_only_floor_support_and_genuine_ready(tmp_path,monkeypatch):
    b,out,original_step=fixture(tmp_path,monkeypatch)
    b._settle_native_world()
    result=json.loads((out/'floor_initial_settle_native_gate.json').read_text())
    assert result['passed'] and b.steps==10000 and b.world.current_time_step_index==10002
    assert b.world.step is original_step and b.applied==1
    assert result['actual_foot_floor_support_by_side']=={'left':True,'right':True}
    assert result['actual_pose_window']['ready'] is True
    assert result['extra_physics_ticks']==0 and result['machine_home_or_deck_observation_created'] is False


@pytest.mark.parametrize('wrong',['q','B'])
def test_wrong_true_native_initial_pose_rejected_before_existing_first_step(tmp_path,monkeypatch,wrong):
    b,out,original_step=fixture(tmp_path,monkeypatch,wrong_q=wrong=='q',wrong_B=wrong=='B')
    with pytest.raises(ValueError,match='before-first-step'):
        b._settle_native_world()
    assert b.steps==0 and b.world.step is original_step


def test_first_native_nonfoot_contact_stops_at_that_existing_step(tmp_path,monkeypatch):
    b,out,original_step=fixture(tmp_path,monkeypatch,contact_tick=117)
    with pytest.raises(ValueError,match='nonfoot external'):
        b._settle_native_world()
    assert b.steps==117 and b.world.step is original_step
    failure=json.loads((out/'floor_initial_settle_collision_failure.json').read_text())
    assert failure['settling_tick']==117
    assert failure['unexpected_native_robot_contacts']==[['/World/Robot/left_wrist/shape','/World/Crate/part01']]


def test_floor_hook_does_not_accept_legacy_elevation_scene(tmp_path):
    scene=tmp_path/'scene';scene.mkdir()
    (scene/'manifest.json').write_text(json.dumps({'elevation_stations':{'shelf_lift':{}}}))
    with pytest.raises(ValueError,match='refuses environmental elevation'):
        install(scene,tmp_path,np.eye(4))
