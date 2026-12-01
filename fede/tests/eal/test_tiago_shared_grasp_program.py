"""CPU program dataflow/guard contracts only; these fixtures certify no grasp."""
import ast
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from fede.eal.interactive_trial import compile_trial_program
from tests.eal.test_tiago_fixed_return_program import EncoderFeedbackFixture, original_object

PROGRAMS=Path(__file__).resolve().parents[2]/'tools/fede/functional_alignment_programs'


def program():
    path=PROGRAMS/'tiago_sorting_v8.py'
    return compile_trial_program(path.read_text(),str(path),execution_mode='native_api_program').__globals__


class CandidateAPI:
    """Detached symbolic API responses; commands here are recorded strings only."""
    def __init__(self,*,visible=True,all_unreachable=False):
        self.visible=visible;self.all_unreachable=all_unreachable;self.calls=[];self.solves=[]
        self.object={'position':[.4,-.1,.7],'quaternion_wxyz':[1.,0.,0.,0.]}
        self.names=[f'j{i}'for i in range(7)]
        self.candidates=[]
        for index,x in enumerate((.6,.4)):
            self.candidates.append({'pose':{'position':[x,-.1,.8],'quaternion_wxyz':[1.,0.,0.,0.],'frame':'world'},
                'pregrasp_pose':{'position':[x,-.1,.9],'quaternion_wxyz':[1.,0.,0.,0.],'frame':'world'},
                'score':1./(index+1),'arm':'right','embodiment':'pal_tiago_dual','pose_contract':'native_tcp',
                'grasp_verified':False,'collision_verified':False})

    def get_task_context(self):return {'target_id':'parcel_target'}
    def observe(self):return {'world_fact':{'physics':{'objects':{'parcel_target':deepcopy(self.object)}}}}
    def get_robot_state(self):return {'embodiment':'pal_tiago_dual','timestamp_s':0.,
        'joint_positions':{**dict.fromkeys(self.names,0.),'torso_lift_joint':.2},
        'arms':{'right':{'end_effector_pose':deepcopy(self.candidates[1]['pose'])}}}
    def segment_text(self,camera,target):
        self.calls.append(('segment_text',camera,target))
        return {'ok':self.visible,'labels':['parcel_target']if self.visible else [],
                'masks':[{'identity':target}]if self.visible else []}
    def generate_grasps(self,camera,mask,**kwargs):
        self.calls.append(('generate_grasps',camera,deepcopy(mask),deepcopy(kwargs)))
        assert mask=={'identity':'parcel_target'}
        assert kwargs=={'arm':'right','max_candidates':32,'backend':'native_geometry','approach_tilt_deg':70.}
        return {'ok':True,'pose_contract':'native_tcp','arm':'right','grasps':deepcopy(self.candidates)}
    def knowledge(self,name):
        assert name=='robot_profile'
        return {'joint_groups':{'right_arm':self.names}}
    def solve_ik(self,targets,*,seed_joints,max_nfev,joint_limit_reserve):
        self.solves.append(deepcopy(targets))
        assert max_nfev==300 and joint_limit_reserve==dict.fromkeys(self.names,[.08,.08])
        assert set(seed_joints)==set(self.names)
        # Optimizer success deliberately does not imply the strict pose gate.
        error=.006 if self.all_unreachable or targets['right']['position'][0]>.5 else .0001
        return {'joint_positions':dict.fromkeys(self.names,.1),
            'quality':{'converged':True,'position_errors_m':{'right':error},'rotation_errors_rad':{'right':.001}}}
    def select_grasp(self,value,*,strategy):
        self.calls.append(('select_grasp',strategy,len(value['grasps'])))
        assert strategy=='highest_score'
        return deepcopy(max(value['grasps'],key=lambda row:row['score']))if value['grasps']else None
    def set_gripper(self,value,**kwargs):self.calls.append(('set_gripper',value,kwargs));return {'ok':True}
    def set_grippers(self,value):self.calls.append(('set_grippers',deepcopy(value)));return {'ok':True}
    def move_torso(self,value):self.calls.append(('move_torso',value));return {'ok':True}
    def reset_torso(self):return {'ok':True}
    def open_gripper(self,**kwargs):return {'ok':True}
    def close_gripper(self,**kwargs):return {'ok':True}
    def navigate_to_pose(self,*args):return {'ok':False,'error':{'type':'blocked_goal'}}


def test_v8_compiles_and_selects_strict_target_API_candidate_without_changing_pose():
    scope=program();api=CandidateAPI();memory={};original=deepcopy(api.candidates)
    scope['capture_pick_candidates'](api,memory)
    selected=scope['choose_pick_candidate'](api,memory)
    assert selected==original[1]
    assert memory['pickup_selected_source_index']==1
    assert memory['pickup_candidates']['grasps']==original==api.candidates
    assert memory['pickup_candidate_ik_checks'][0]['pregrasp_strict_accepted']is False
    assert api.calls[-1]==('select_grasp','highest_score',1)
    assert not any(row[0]in {'set_gripper','set_grippers','move_torso'}for row in api.calls)


def test_v8_pregrasp_and_final_waypoint_are_exact_original_API_targets():
    scope=program();api=CandidateAPI();memory={}
    scope['capture_pick_candidates'](api,memory)
    selected=scope['choose_pick_candidate'](api,memory);original=deepcopy(selected);waypoints=[]
    scope['source_waypoint']=lambda api,memory,point,rotation,label:waypoints.append((np.array(point),np.array(rotation),label))
    scope['execute_selected_pick_candidate'](api,memory,selected)
    assert len(waypoints)==25
    np.testing.assert_array_equal(waypoints[0][0],original['pregrasp_pose']['position'])
    np.testing.assert_array_equal(waypoints[-1][0],original['pose']['position'])
    assert selected==original==memory['pickup_selected']
    assert memory['pickup_commanded_API_pose']==original['pose']


def test_v8_missing_target_mask_refuses_before_generation_or_actions():
    api=CandidateAPI(visible=False)
    with pytest.raises(ValueError,match='visible native semantic mask'):
        program()['capture_pick_candidates'](api,{})
    assert [row[0]for row in api.calls]==['segment_text']


@pytest.mark.parametrize('fault',['target_moved','all_source_IK_refused'])
def test_v8_source_refusals_never_become_pick_commands(fault):
    scope=program();api=CandidateAPI(all_unreachable=fault=='all_source_IK_refused');memory={}
    scope['capture_pick_candidates'](api,memory)
    if fault=='target_moved':api.object['position'][0]+=.0031
    with pytest.raises(ValueError,match='moved|no original API candidate'):
        scope['choose_pick_candidate'](api,memory)
    assert not any(row[0]in {'set_gripper','set_grippers','move_torso'}for row in api.calls)
    if fault=='target_moved':assert api.solves==[]


def test_v8_policy_explicitly_calls_both_setters_after_target_capture():
    scope=program();api=CandidateAPI();memory={}
    scope['shared_tool_checks']=lambda api,memory,task:api.calls.append(('shared_checks_fixture',))
    scope['contact_check']=lambda api,memory:api.calls.append(('contact_check_fixture',))
    scope['policy'](api,memory,{})
    names=[row[0]for row in api.calls]
    assert names.index('generate_grasps')<names.index('set_gripper')<names.index('set_grippers')<names.index('shared_checks_fixture')
    assert next(row for row in api.calls if row[0]=='set_gripper')[1:]==(.9,{'arm':'right','max_steps':400})
    assert next(row for row in api.calls if row[0]=='set_grippers')[1]=={'left':1.,'right':1.}


def test_v8_preserves_v7_return_and_original_stable_release_contracts():
    old=(PROGRAMS/'tiago_sorting_v7.py').read_text();new=(PROGRAMS/'tiago_sorting_v8.py').read_text()
    def functions(source):return {node.name:ast.dump(node,include_attributes=False)for node in ast.parse(source).body if isinstance(node,ast.FunctionDef)}
    a,b=functions(old),functions(new)
    for name in ['return_contact_guard','stop_return','object_goal_tcp','rotation_distance','quaternion_step',
                 'fixed_target_motor_reference','measured_return_to_support','source_waypoint']:
        assert a[name]==b[name],name
    def stable(source):
        begin=source.index("    memory['contact_release']")
        end=source.index("    api.mark('unscored_contact_lift_place_closed')",begin)
        return source[begin:end]
    assert stable(old)==stable(new)


def test_v8_unchanged_return_holds_fixed_waypoints_through_encoder_lag():
    api=EncoderFeedbackFixture();memory={}
    program()['measured_return_to_support'](api,memory,original_object(),original_object())
    assert memory['measured_return']['phase']=='support_observed'
    assert memory['measured_return']['segments'][0]['commands']>5
    assert api.maximum_seen_x<.05 and api.normal_commands<900
    assert api.commands[-1]['seconds']==.004
    assert 'stable_place_observed'not in memory
