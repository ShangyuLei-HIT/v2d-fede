"""Main Tote return contracts through the real compiler; CPU data facades only."""
import copy
import ast
from pathlib import Path

import numpy as np
import pytest

from fede.eal.interactive_trial import compile_trial_program
from fede.eal.logistics_skills import LogisticsSkills

ROOT = Path(__file__).resolve().parents[2]
PROGRAM = ROOT / 'tools/fede/functional_alignment_programs/tote_v13.py'
LEGACY_PROGRAM = ROOT / 'tools/fede/functional_alignment_programs/tote_v11.py'


@pytest.fixture
def code():
    # Compile the real Main consumer without executing its policy or native tools.
    return compile_trial_program(PROGRAM.read_text(), str(PROGRAM),
        execution_mode='native_api_program').__globals__


class DataAPI:
    """All values are deliberate CPU fixtures, not simulated physical events."""
    def __init__(self,robot='g1_dex3'):
        self.robot=robot;self.tick=1000;self.body_shift=0.;self.commands=[];self.solves=[]
        self.reads={'observe':0,'state':0};self.clock_source='native_physics_tick_over_frozen_rate'
        self.clock_hz=None;self.clock_time_offset=0.;self.rate_change_tick=None;self.maximum_seconds=.1
        self.executions=[];self.force_peak=5.;self.force_valid=True;self.missing_cargo=False
        self.support=None;self.held=['left_gripper','right_gripper'];self.z=1.1;self.linear=[0.,0.,0.]
        self.quantum=.001 if robot=='g1_dex3' else 1/120
        self.names={s:[s+'_joint_'+str(i) for i in range(7)] for s in ['left','right']}
        self.joints={n:0. for names in self.names.values() for n in names}
        self.profile={'id':robot,'joint_groups':{s+'_arm':names for s,names in self.names.items()},
            'joints':{n:{'control':'position','control_limits':[-3.,3.]} for n in self.joints}}
        if robot=='pal_tiago_dual':self.profile['joints']['wheel']={'control':'velocity','control_limits':[-1.,1.]}

    def knowledge(self,name):
        return copy.deepcopy(self.profile if name=='robot_profile' else
            {'regions':{'original_support':{'support_prim_path':'/World/Fixtures/support'}}})

    def get_controller_metadata(self):
        return {'duration':{'quantum_seconds':self.quantum,'maximum_seconds':self.maximum_seconds}}

    def observe(self):
        self.reads['observe']+=1
        hz=self.clock_hz or 1/self.quantum
        if self.rate_change_tick is not None and self.tick>=self.rate_change_tick:hz/=2
        return {'physics_tick':self.tick,'sim_time':self.tick/hz+self.clock_time_offset,'sample_id':'CPU_'+str(self.tick),
            'world_fact':{'physics_valid':True,'robot_fallen':False,
            'clock':{'physics_hz':hz,'source':self.clock_source},
            'tote_exchange':{'bins':{'loaded':{'position':[0.,0.,self.z],
                'quaternion_xyzw':[0.,0.,0.,1.],'linear_velocity':list(self.linear),
                'angular_velocity':[0.,0.,0.],'held_by':list(self.held),'support_id':self.support}},
                'products':{'goods':{'position':[0.,0.,self.z+.03],'quaternion_xyzw':[0.,0.,0.,1.]}}},
            'controller_state':{'position_targets':copy.deepcopy(self.joints)},
            'native_hand_object_contact':{'schema':'fede.eal.native_hand_contact_window.v1',
                'source':'already_copied_PhysX_contact_report_journal_rows','available':self.force_valid,
                'invalid_reasons':[],'native_steps':1,'physics_tick_start':self.tick-1,'physics_tick_end':self.tick,
                'tracked_objects':{'loaded':'/World/Task/loaded','goods':'/World/Task/goods'},
                'tracked_robot_links':{'left_hand_index':'/World/Robot/left','right_hand_index':'/World/Robot/right'},
                'pairs':[{'object_id':'loaded','robot_link':'left_hand_index','normal_mean_n':3.,
                    'normal_peak_step_n':self.force_peak,'friction_mean_n':0.,'friction_peak_step_n':0.}]}}}

    def get_robot_state(self):
        self.reads['state']+=1
        return {'embodiment':self.robot,'timestamp_s':self.tick*self.quantum,
            'joint_positions':copy.deepcopy(self.joints),
            'arms':{s:{'joint_positions':[self.joints[n] for n in names],
                'end_effector_pose':{'position':[-.05 if s=='left' else .05,self.body_shift,self.z],
                    'quaternion_wxyz':[1.,0.,0.,0.]}} for s,names in self.names.items()}}

    def plan_synchronized_motion(self,goals,strategy):
        assert strategy=={'trajectory_planner':'curobo'}
        for target in goals.values():
            # This is the actual public Pose parser, not a copy or permissive mock.
            parsed=LogisticsSkills._pose(None,target)
            assert set(parsed)=={'position','rotation'}
        attachments=[{'object_id':'loaded','arms':['left','right'],'spheres':[{'radius':.1}]}]
        if not self.missing_cargo:
            attachments.append({'object_id':'goods','contained_by':'loaded','arms':['left','right'],'spheres':[{'radius':.01}]})
        return {'ok':True,'collision_aware':True,'trajectory':{'planning_context':{
            'scene':[{'name':'/World/Fixtures/support/Collision'}],'attachments':attachments}}}

    def execute_trajectory(self,path):
        self.executions.append(copy.deepcopy(path));return {'ok':True,'status':'commands_executed'}

    def solve_ik(self,targets,**kwargs):
        self.solves.append(copy.deepcopy(targets))
        return {'joint_positions':copy.deepcopy(self.joints),'quality':{'converged':True,
            'position_errors_m':{'left':0.,'right':0.},'rotation_errors_rad':{'left':0.,'right':0.}}}

    def command(self,command):
        self.commands.append(copy.deepcopy(command));self.tick+=round(command['seconds']/self.quantum)


def begin(code,api):
    memory={}
    handoff={'schema':'fede.native_controller.loaded_tote_tools_handoff.v1',
        'protocol':'loaded_tote_tools_v1','token':'CPU-fixture-root-pick-0','physical_episode_id':'CPU-fixture',
        'tote_id':'loaded','expected_product_ids':['goods'],'original_support_id':'original_support',
        'initial_tote':{'position':[0.,0.,1.],'quaternion_xyzw':[0.,0.,0.,1.],
            'support_id':'original_support'}}
    code['loaded_return_begin'](api,memory,handoff)
    return memory


def test_actual_compiler_body_drift_reanchors_same_absolute_reference(code):
    api=DataAPI();memory=begin(code,api)
    code['loaded_return_contact_step'](api,memory)
    fixed=copy.deepcopy(memory['loaded_guarded_return']['current_object_reference'])
    memory['loaded_guarded_return']['segment']['commands']=5
    api.body_shift=.006
    code['loaded_return_contact_step'](api,memory)
    assert api.solves[0]==api.solves[1]
    assert memory['loaded_guarded_return']['current_object_reference']==fixed
    assert memory['loaded_guarded_return']['reanchors']==1
    np.testing.assert_allclose(np.array(fixed)[:3,3],[0,0,1.098])


def test_first_correct_support_stops_before_solve_or_downward_integration(code):
    api=DataAPI();memory=begin(code,api);api.support='original_support';api.z=1.
    result=code['loaded_return_contact_step'](api,memory)
    assert result=={'status':'support_observed','needs_original_source_release':True,'native_success_claimed':False}
    assert api.solves==[]
    assert memory['loaded_guarded_return']['reference_offsets'] is None
    assert memory['loaded_guarded_return']['contact_commands']==0
    assert api.commands==[{'seconds':.001,'base_velocity':[0.,0.,0.],
        'arm_targets':{'left':[0.]*7,'right':[0.]*7}}]


def test_lost_bilateral_custody_cannot_continue_descent(code):
    api=DataAPI();memory=begin(code,api);api.held=['left_gripper']
    with pytest.raises(ValueError,match='bilateral native custody lost'):
        code['loaded_return_contact_step'](api,memory)
    assert api.solves==[]
    assert memory['loaded_guarded_return']['contact_commands']==0
    assert memory['loaded_guarded_return']['abort']['no_further_descent'] is True
    assert api.commands[-1]['arm_targets']=={'left':[0.]*7,'right':[0.]*7}


def test_approach_must_retain_all_goods_and_original_support(code):
    api=DataAPI();api.missing_cargo=True
    with pytest.raises(ValueError,match='contained goods or support scene'):
        begin(code,api)
    assert not api.executions and not api.solves


@pytest.mark.parametrize('robot,peak,raises',[('g1_dex3',51.,True),('pal_tiago_dual',51.,False)])
def test_real_source_force_policies_are_distinct_without_invented_TIAGO_cap(code,robot,peak,raises):
    api=DataAPI(robot);api.force_peak=peak
    if raises:
        with pytest.raises(ValueError,match='source per-object force peak stop'):begin(code,api)
    else:
        memory=begin(code,api)
        policy=memory['loaded_guarded_return']['force_policy']
        assert policy['peak_stop_n'] is None and policy['unsupported']=='no_original_scalar_force_cap'
        assert memory['loaded_guarded_return']['force_samples'][0]['peak_per_object_n']=={'loaded':51.}
        assert 'base_velocity' not in api.commands[-1] if api.commands else True


@pytest.mark.parametrize('kind',['unavailable','nonfinite'])
def test_invalid_native_force_stops_even_TIAGO_without_scalar_cap(code,kind):
    api=DataAPI('pal_tiago_dual');memory=begin(code,api)
    if kind=='unavailable':api.force_valid=False
    else:api.force_peak=float('nan')
    with pytest.raises(ValueError,match='force window missing, stale or invalid|nonfinite or negative native contact force'):
        code['loaded_return_contact_step'](api,memory)
    assert api.solves==[]
    assert api.commands[-1]['joint_velocities']=={'wheel':0.}


def test_wrong_support_never_allows_more_descent_or_claims_source_release(code):
    api=DataAPI();memory=begin(code,api);api.support='different_fixture';api.z=1.
    with pytest.raises(ValueError,match='unexpected support contact'):
        code['loaded_return_contact_step'](api,memory)
    assert not api.solves
    assert memory['loaded_guarded_return']['contact_commands']==0
    assert memory['loaded_guarded_return']['phase']=='contact_return'


def test_source_release_still_needs_two_real_native_windows_and_stable_original_support(code):
    api=DataAPI();memory=begin(code,api);api.support='original_support';api.z=1.
    code['loaded_return_contact_step'](api,memory)
    # Fixture represents an independently executed source suffix, not a helper action.
    api.held=[];start=api.tick
    result=code['verify_loaded_return_release'](api,memory)
    assert api.tick-start==1500
    assert result=={'stable_placement':True,'original_task_success_claimed':False}
    assert memory['loaded_guarded_return']['phase']=='released_stable'


def test_rotation_only_IK_mapping_is_not_a_public_planner_Pose(code):
    log = {'object_from_tcp': {'left': np.eye(4).tolist(), 'right': np.eye(4).tolist()}}
    ik_targets = code['loaded_goals'](log, np.eye(4))
    for target in ik_targets.values():
        with pytest.raises(ValueError, match='pose requires exactly one quaternion_wxyz or rpy_deg'):
            LogisticsSkills._pose(None, target)
    planner_targets = code['loaded_planner_goals'](log, np.eye(4))
    for target in planner_targets.values():
        assert target['frame'] == 'world'
        LogisticsSkills._pose(None, target)


@pytest.mark.parametrize('q',[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.],[.5,.5,.5,.5]])
def test_planner_world_pose_conversion_uses_real_parser_and_same_IK_rotation(code,q):
    matrix=code['loaded_frame']([.1,.2,.3],[q[1],q[2],q[3],q[0]])
    pose={'position':matrix[:3,3].tolist(),'quaternion_wxyz':code['loaded_matrix_quaternion'](matrix[:3,:3]),'frame':'world'}
    parsed=LogisticsSkills._pose(None,pose)
    np.testing.assert_allclose(parsed['position'],matrix[:3,3],atol=1e-12)
    np.testing.assert_allclose(parsed['rotation'],matrix[:3,:3],atol=1e-12)


@pytest.mark.parametrize('linear',[[float('nan'),0.,0.],[0.,0.],[float('inf'),0.,0.]])
def test_nonfinite_or_wrong_shape_linear_velocity_cannot_pass_stability(code,linear):
    api=DataAPI();memory=begin(code,api);api.support='original_support';api.z=1.
    code['loaded_return_contact_step'](api,memory)
    api.held=[];api.linear=linear
    with pytest.raises(ValueError,match='native linear velocity shape or finiteness invalid'):
        code['verify_loaded_return_release'](api,memory)
    assert not memory['loaded_guarded_return'].get('stable_original_support_release')


def test_G1_contact_reference_step_keeps_original_Probe_slew_limit(code):
    api=DataAPI();memory=begin(code,api)
    def solve(targets,**kwargs):
        return {'joint_positions':{n:.2 for n in api.joints},'quality':{'converged':True,
            'position_errors_m':{'left':0.,'right':0.},'rotation_errors_rad':{'left':0.,'right':0.}}}
    api.solve_ik=solve
    code['loaded_return_contact_step'](api,memory)
    for values in api.commands[-1]['arm_targets'].values():
        np.testing.assert_allclose(values,[.15*.04]*7)
    assert memory['loaded_guarded_return']['motor_step_limit_rad']==.15*.04


def test_clock_single_canonical_guard_AST_and_wrappers_do_not_duplicate_reads_or_store_snapshots(code):
    original_tree=ast.parse(LEGACY_PROGRAM.read_text())
    original=next(n for n in original_tree.body if isinstance(n,ast.FunctionDef) and n.name=='native_observation_clock')
    extracted=ast.parse(PROGRAM.read_text())
    packet=next(n for n in extracted.body if isinstance(n,ast.FunctionDef) and n.name=='native_clock_packet')
    assert ast.dump(next(n for n in original.body if isinstance(n,ast.If)))==ast.dump(next(n for n in packet.body if isinstance(n,ast.If)))
    api=DataAPI();small=code['native_observation_clock'](api)
    assert api.reads=={'observe':1,'state':1}
    assert 'native_observation' not in small and 'native_robot_state' not in small
    api=DataAPI();full=code['native_observation_clock_snapshot'](api)
    assert api.reads=={'observe':1,'state':1}
    assert full['native_observation']['physics_tick']==api.tick
    assert full['native_robot_state']['timestamp_s']==api.tick*api.quantum


@pytest.mark.parametrize('defect',['source','canonical_time','rate_quantum','rate_changed'])
def test_illegal_native_clock_or_rate_cannot_pass_release_window(code,defect):
    api=DataAPI();memory=begin(code,api);api.support='original_support';api.z=1.
    code['loaded_return_contact_step'](api,memory);api.held=[]
    if defect=='source':api.clock_source='unknown'
    elif defect=='canonical_time':api.clock_time_offset=.001
    elif defect=='rate_quantum':api.clock_hz=500.
    else:api.rate_change_tick=api.tick+1
    with pytest.raises(ValueError,match='native stability window requires|clock rate/quantum|stability window native tick'):
        code['verify_loaded_return_release'](api,memory)
    assert not memory['loaded_guarded_return'].get('stable_original_support_release')


def test_release_windows_obey_published_maximum_and_keep_only_small_clock_packets(code):
    api=DataAPI();api.maximum_seconds=.05;memory=begin(code,api)
    api.support='original_support';api.z=1.
    code['loaded_return_contact_step'](api,memory);api.held=[];start=api.tick
    code['verify_loaded_return_release'](api,memory)
    assert api.tick-start==1500
    assert all(c['seconds']<=.05 for c in api.commands)
    for window in memory['loaded_guarded_return']['release_clock_windows']:
        assert window['maximum_chunk_seconds']==.05
        assert all(k not in window['start'] for k in ['native_observation','native_robot_state'])
